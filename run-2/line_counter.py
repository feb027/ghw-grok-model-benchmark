"""Bidirectional line-crossing people counter (pure Python, single file)."""

from __future__ import annotations

import unittest
from dataclasses import dataclass
from math import hypot
from typing import Iterable, Sequence

Detection = tuple[int, float, float, int]  # track_id, cx, cy, frame_idx


@dataclass
class _Track:
    side: int  # +1 / -1 once armed; 0 unknown
    x: float
    y: float
    frame: int
    last_count_frame: int | None = None
    armed_x: float | None = None
    armed_y: float | None = None


class LineCounter:
    """Count unique crossings of a finite oriented segment.

    Side sign is the 2D cross product of the line direction with the vector
    from (x1, y1) to the point, divided by segment length.  Forward is
    + → −; reverse is − → +.

    A track must leave the hysteresis band on one side, then leave it on the
    opposite side, and the path between those armed points must intersect the
    finite segment.  After a count, the same track is ignored for
    ``cooldown_frames``.  IDs not seen for more than ``max_age`` frames are
    forgotten (so reused tracker IDs start clean).
    """

    def __init__(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        hysteresis: float = 10.0,
        cooldown_frames: int = 15,
        max_age: int = 30,
    ) -> None:
        dx, dy = x2 - x1, y2 - y1
        length = hypot(dx, dy)
        if length < 1e-12:
            raise ValueError("counting line must have non-zero length")
        if hysteresis < 0:
            raise ValueError("hysteresis must be >= 0")
        self._x1, self._y1 = x1, y1
        self._dx, self._dy = dx, dy
        self._length = length
        self.hysteresis = hysteresis
        self.cooldown_frames = cooldown_frames
        self.max_age = max_age
        self.forward = 0
        self.reverse = 0
        self._tracks: dict[int, _Track] = {}

    @property
    def active_ids(self) -> set[int]:
        return set(self._tracks)

    def update(
        self,
        detections: Sequence[Detection] | Iterable[Detection],
        *,
        frame_idx: int | None = None,
    ) -> None:
        dets = list(detections)
        now = frame_idx
        if now is None and dets:
            now = max(d[3] for d in dets)
        if now is not None:
            self._evict(now)
        for track_id, cx, cy, fidx in dets:
            self._step(track_id, cx, cy, fidx)

    def _evict(self, now: int) -> None:
        dead = [tid for tid, tr in self._tracks.items() if now - tr.frame > self.max_age]
        for tid in dead:
            del self._tracks[tid]

    def _signed_distance(self, x: float, y: float) -> float:
        return (self._dx * (y - self._y1) - self._dy * (x - self._x1)) / self._length

    def _side(self, dist: float) -> int:
        if dist > self.hysteresis:
            return 1
        if dist < -self.hysteresis:
            return -1
        return 0

    def _path_hits_segment(self, px: float, py: float, qx: float, qy: float) -> bool:
        """True iff segment PQ intersects the finite counting segment."""
        bx, by = self._dx, self._dy
        sx, sy = qx - px, qy - py
        denom = bx * sy - by * sx
        if abs(denom) < 1e-12:
            return False
        rx, ry = px - self._x1, py - self._y1
        t = (rx * sy - ry * sx) / denom  # position on counting line
        u = (rx * by - ry * bx) / denom  # position on PQ
        return 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0

    def _step(self, track_id: int, cx: float, cy: float, frame_idx: int) -> None:
        dist = self._signed_distance(cx, cy)
        side = self._side(dist)
        tr = self._tracks.get(track_id)
        if tr is None:
            self._tracks[track_id] = _Track(
                side=side,
                x=cx,
                y=cy,
                frame=frame_idx,
                armed_x=cx if side else None,
                armed_y=cy if side else None,
            )
            return

        if (
            side
            and tr.side
            and side != tr.side
            and tr.armed_x is not None
            and tr.armed_y is not None
            and self._path_hits_segment(tr.armed_x, tr.armed_y, cx, cy)
        ):
            cooled = (
                tr.last_count_frame is not None
                and frame_idx - tr.last_count_frame < self.cooldown_frames
            )
            if not cooled:
                if tr.side > 0:
                    self.forward += 1
                else:
                    self.reverse += 1
                tr.last_count_frame = frame_idx

        if side:
            tr.side = side
            tr.armed_x, tr.armed_y = cx, cy
        tr.x, tr.y, tr.frame = cx, cy, frame_idx


class LineCounterTests(unittest.TestCase):
    def _counter(self, **kwargs: float | int) -> LineCounter:
        # Horizontal segment y=100, x in [0, 200].  cy>100 is +; cy<100 is −.
        opts: dict[str, float | int] = dict(
            hysteresis=15.0, cooldown_frames=8, max_age=5
        )
        opts.update(kwargs)
        return LineCounter(0.0, 100.0, 200.0, 100.0, **opts)  # type: ignore[arg-type]

    def test_normal_forward_crossing(self) -> None:
        c = self._counter()
        c.update([(1, 100.0, 160.0, 0), (1, 100.0, 40.0, 1)])
        self.assertEqual(c.forward, 1)
        self.assertEqual(c.reverse, 0)

    def test_reverse_crossing(self) -> None:
        c = self._counter()
        c.update([(7, 80.0, 40.0, 0), (7, 80.0, 160.0, 1)])
        self.assertEqual(c.forward, 0)
        self.assertEqual(c.reverse, 1)

    def test_jitter_on_line_no_double_count(self) -> None:
        c = self._counter(hysteresis=20.0, cooldown_frames=0)
        frames: list[Detection] = [
            (3, 100.0, 150.0, 0),
            (3, 100.0, 50.0, 1),  # one real forward crossing
            (3, 100.0, 108.0, 2),
            (3, 100.0, 92.0, 3),
            (3, 100.0, 105.0, 4),
            (3, 100.0, 95.0, 5),
            (3, 100.0, 110.0, 6),
        ]
        for det in frames:
            c.update([det])
        self.assertEqual(c.forward, 1)
        self.assertEqual(c.reverse, 0)

    def test_crossing_outside_finite_segment(self) -> None:
        c = self._counter()
        c.update([(4, 300.0, 160.0, 0), (4, 300.0, 40.0, 1)])
        self.assertEqual(c.forward, 0)
        self.assertEqual(c.reverse, 0)

    def test_stale_id_cleanup(self) -> None:
        c = self._counter(max_age=5)
        c.update([(9, 100.0, 160.0, 0)])
        self.assertIn(9, c.active_ids)
        c.update([(2, 50.0, 160.0, 6)])  # 6 - 0 > 5
        self.assertNotIn(9, c.active_ids)
        self.assertIn(2, c.active_ids)
        c.update([], frame_idx=12)
        self.assertEqual(c.active_ids, set())


if __name__ == "__main__":
    unittest.main()
