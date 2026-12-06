"""Bidirectional line-crossing counter for tracked people.

Detections are ``(track_id, cx, cy, frame_idx)``. The counter watches one
directed segment ``(x1, y1) -> (x2, y2)``. Signed distance to the infinite
line is the cross product

    dx * (cy - y1) - dy * (cx - x1)

divided by segment length. Positive means the point is to the left of the
direction of travel.

A count is emitted only when a track commits from one outer side of the
hysteresis band to the other, the straight step that crossed the line hits
the finite segment, and that track's cooldown has elapsed. Forward is
negative -> positive. Reverse is positive -> negative. Per-track state older
than ``max_age`` frames is discarded.

Run ``python line_counter.py`` to execute the unit tests.
"""

from __future__ import annotations

import math
import unittest
from collections.abc import Iterable
from dataclasses import dataclass
from typing import NamedTuple

_EPS = 1e-9


class Detection(NamedTuple):
    """One centroid observation from a multi-object tracker."""

    track_id: int
    cx: float
    cy: float
    frame_idx: int


@dataclass
class _Track:
    """Per-id memory for the crossing state machine."""

    x: float
    y: float
    last_frame: int
    committed: int = 0  # -1 / +1 outside the band, 0 if not yet committed
    armed: bool = False  # an on-segment zero-crossing is waiting to commit
    cooldown_until: int = 0


class LineCounter:
    """Count people crossing a directed line segment in both directions.

    Parameters
    ----------
    hysteresis:
        Half-width of the dead band, in the same units as the coordinates.
        A track must pass strictly beyond this distance before its side commits.
    cooldown:
        Frames after a count during which that track cannot count again.
    max_age:
        Drop a track once the current frame is more than this many frames
        past its last observation. A reused id then starts with a clean state.
    """

    def __init__(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        hysteresis: float = 8.0,
        cooldown: int = 15,
        max_age: int = 30,
    ) -> None:
        if hysteresis < 0 or cooldown < 0 or max_age < 0:
            raise ValueError("hysteresis, cooldown, and max_age must be non-negative")
        self.x1 = float(x1)
        self.y1 = float(y1)
        self.x2 = float(x2)
        self.y2 = float(y2)
        self.hysteresis = float(hysteresis)
        self.cooldown = int(cooldown)
        self.max_age = int(max_age)
        self._dx = self.x2 - self.x1
        self._dy = self.y2 - self.y1
        self._len_sq = self._dx * self._dx + self._dy * self._dy
        self._length = math.sqrt(self._len_sq)
        if self._length == 0.0:
            raise ValueError("counting segment must have non-zero length")
        self.forward_count = 0
        self.reverse_count = 0
        self._tracks: dict[int, _Track] = {}

    def update(self, detections: Iterable[Detection]) -> None:
        """Advance the state machine with one batch of detections."""
        by_frame: dict[int, list[Detection]] = {}
        for det in detections:
            by_frame.setdefault(det.frame_idx, []).append(det)
        for frame_idx in sorted(by_frame):
            self._evict(frame_idx)
            for det in by_frame[frame_idx]:
                self._observe(det)

    def active_ids(self) -> frozenset[int]:
        """Track ids that still have live state."""
        return frozenset(self._tracks)

    def _evict(self, frame_idx: int) -> None:
        stale = [
            track_id
            for track_id, track in self._tracks.items()
            if frame_idx - track.last_frame > self.max_age
        ]
        for track_id in stale:
            del self._tracks[track_id]

    def _observe(self, det: Detection) -> None:
        side = self._side(det.cx, det.cy)
        track = self._tracks.get(det.track_id)
        if track is None:
            self._tracks[det.track_id] = _Track(det.cx, det.cy, det.frame_idx, side)
            return
        # Latch a real segment hit before committing the new side, so a single
        # step that both crosses the segment and clears the band still counts.
        if self._path_crosses_segment(track.x, track.y, det.cx, det.cy):
            track.armed = True
        self._commit(track, side, det.frame_idx)
        track.x = det.cx
        track.y = det.cy
        track.last_frame = det.frame_idx

    def _commit(self, track: _Track, side: int, frame_idx: int) -> None:
        if side == 0:
            return  # inside the band: keep the previous committed side and arm
        if side == track.committed:
            track.armed = False  # fell back to the same side; the poke did not count
            return
        previous = track.committed
        if previous != 0 and track.armed and frame_idx >= track.cooldown_until:
            if previous < 0:
                self.forward_count += 1
            else:
                self.reverse_count += 1
            track.cooldown_until = frame_idx + self.cooldown
        track.committed = side
        track.armed = False

    def _side(self, x: float, y: float) -> int:
        distance = self._cross(x, y) / self._length
        if distance > self.hysteresis:
            return 1
        if distance < -self.hysteresis:
            return -1
        return 0

    def _cross(self, x: float, y: float) -> float:
        return self._dx * (y - self.y1) - self._dy * (x - self.x1)

    def _path_crosses_segment(
        self, ax: float, ay: float, bx: float, by: float
    ) -> bool:
        """True when segment AB intersects the finite counting segment."""
        ca = self._cross(ax, ay)
        cb = self._cross(bx, by)
        if ca == 0.0 and cb == 0.0:
            return False  # motion along the infinite line is not a crossing
        if ca * cb > 0.0:
            return False
        denom = ca - cb
        t = ca / denom
        if t < -_EPS or t > 1.0 + _EPS:
            return False
        ix = ax + t * (bx - ax)
        iy = ay + t * (by - ay)
        u = ((ix - self.x1) * self._dx + (iy - self.y1) * self._dy) / self._len_sq
        return -_EPS <= u <= 1.0 + _EPS

    def __repr__(self) -> str:
        return (
            f"LineCounter(forward={self.forward_count}, reverse={self.reverse_count}, "
            f"tracks={len(self._tracks)})"
        )


class TestLineCounter(unittest.TestCase):
    def test_forward_crossing(self) -> None:
        # Directed diagonal. Positive side is the left half-plane, y > x.
        counter = LineCounter(0.0, 0.0, 100.0, 100.0, hysteresis=5.0, cooldown=0, max_age=30)
        counter.update(
            [
                Detection(1, 50.0, 0.0, 0),  # negative side
                Detection(1, 0.0, 50.0, 1),  # positive side, crosses at (25, 25)
            ]
        )
        self.assertEqual((counter.forward_count, counter.reverse_count), (1, 0))

    def test_reverse_crossing(self) -> None:
        counter = LineCounter(0.0, 0.0, 100.0, 100.0, hysteresis=5.0, cooldown=0, max_age=30)
        counter.update(
            [
                Detection(1, 0.0, 50.0, 0),  # positive side
                Detection(1, 50.0, 0.0, 1),  # negative side
            ]
        )
        self.assertEqual((counter.forward_count, counter.reverse_count), (0, 1))

    def test_jitter_no_double_count(self) -> None:
        # Horizontal segment y=50 on x in [0, 100]. Band is 40 <= y <= 60.
        counter = LineCounter(0.0, 50.0, 100.0, 50.0, hysteresis=10.0, cooldown=20, max_age=100)
        counter.update(
            [
                Detection(1, 50.0, 0.0, 0),
                Detection(1, 50.0, 55.0, 1),
                Detection(1, 50.0, 45.0, 2),
                Detection(1, 50.0, 58.0, 3),
                Detection(1, 50.0, 42.0, 4),
                Detection(1, 50.0, 52.0, 5),
                Detection(1, 50.0, 10.0, 6),  # back on the original side
            ]
        )
        self.assertEqual((counter.forward_count, counter.reverse_count), (0, 0))

        counter.update([Detection(1, 50.0, 100.0, 7)])
        self.assertEqual((counter.forward_count, counter.reverse_count), (1, 0))

        # Full reversals inside the cooldown window must not count again.
        counter.update(
            [
                Detection(1, 50.0, 0.0, 8),
                Detection(1, 50.0, 100.0, 9),
            ]
        )
        self.assertEqual((counter.forward_count, counter.reverse_count), (1, 0))

    def test_crossing_outside_segment(self) -> None:
        counter = LineCounter(0.0, 50.0, 100.0, 50.0, hysteresis=5.0, cooldown=0, max_age=30)
        counter.update(
            [
                Detection(1, 250.0, 0.0, 0),
                Detection(1, 250.0, 100.0, 1),
            ]
        )
        self.assertEqual((counter.forward_count, counter.reverse_count), (0, 0))
        # The same geometry counts when the path hits the segment itself.
        counter.update(
            [
                Detection(2, 50.0, 0.0, 2),
                Detection(2, 50.0, 100.0, 3),
            ]
        )
        self.assertEqual((counter.forward_count, counter.reverse_count), (1, 0))

    def test_stale_id_cleanup(self) -> None:
        counter = LineCounter(0.0, 50.0, 100.0, 50.0, hysteresis=5.0, cooldown=0, max_age=10)
        counter.update(
            [
                Detection(7, 50.0, 0.0, 0),
                Detection(3, 10.0, 0.0, 0),
                Detection(7, 50.0, 100.0, 10),  # age 10 is still inside the window
            ]
        )
        self.assertEqual(counter.forward_count, 1)
        self.assertEqual(counter.active_ids(), frozenset({7, 3}))

        # Frame 21 is more than max_age past both last sightings.
        counter.update([Detection(7, 50.0, 0.0, 21)])
        self.assertNotIn(3, counter.active_ids())
        self.assertEqual(counter.reverse_count, 0)
        self.assertEqual(counter.active_ids(), frozenset({7}))

        # The reused id is a new track and can count again from a clean side.
        counter.update([Detection(7, 50.0, 100.0, 22)])
        self.assertEqual((counter.forward_count, counter.reverse_count), (2, 0))


if __name__ == "__main__":
    unittest.main()
