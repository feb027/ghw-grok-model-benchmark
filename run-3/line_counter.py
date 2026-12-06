"""Bidirectional line-crossing counter for tracked detections."""

from __future__ import annotations

import math
import unittest
from dataclasses import dataclass, field
from typing import Dict, Iterable, Tuple

Detection = Tuple[int, float, float, int]  # track_id, cx, cy, frame_idx


@dataclass
class _TrackState:
    side: int  # -1, 0 (unset), +1 relative to oriented line
    last_frame: int
    cooldown_until: int


@dataclass
class LineCounter:
    """Count crossings of an oriented segment using per-track hysteresis and cooldown."""

    x1: float
    y1: float
    x2: float
    y2: float
    hysteresis: float = 5.0
    cooldown_frames: int = 10
    max_age: int = 30
    forward_total: int = 0
    reverse_total: int = 0
    _tracks: Dict[int, _TrackState] = field(default_factory=dict, repr=False)

    def process(self, detections: Iterable[Detection]) -> Tuple[int, int]:
        """Update state from detections; return (forward_delta, reverse_delta) this call."""
        by_frame: Dict[int, list[Tuple[int, float, float]]] = {}
        for track_id, cx, cy, frame_idx in detections:
            by_frame.setdefault(frame_idx, []).append((track_id, cx, cy))

        fwd_delta = rev_delta = 0
        for frame_idx in sorted(by_frame):
            fwd_delta, rev_delta = self._step_frame(frame_idx, by_frame[frame_idx], fwd_delta, rev_delta)
        return fwd_delta, rev_delta

    def _step_frame(
        self,
        frame_idx: int,
        items: list[Tuple[int, float, float]],
        fwd_delta: int,
        rev_delta: int,
    ) -> Tuple[int, int]:
        self._evict_stale(frame_idx)
        seen: set[int] = set()
        for track_id, cx, cy in items:
            seen.add(track_id)
            if not self._within_segment(cx, cy):
                st = self._tracks.get(track_id)
                if st is not None:
                    st.last_frame = frame_idx
                continue

            dist = self._signed_distance(cx, cy)
            st = self._tracks.get(track_id)
            if st is None:
                self._tracks[track_id] = _TrackState(
                    side=self._quantize_side(dist, 0),
                    last_frame=frame_idx,
                    cooldown_until=0,
                )
                continue

            prev_side = st.side
            new_side = self._quantize_side(dist, prev_side)
            st.last_frame = frame_idx

            if (
                prev_side != 0
                and new_side != 0
                and prev_side != new_side
                and frame_idx >= st.cooldown_until
                and self._within_segment(cx, cy)
            ):
                if prev_side < 0 < new_side:
                    self.forward_total += 1
                    fwd_delta += 1
                elif prev_side > 0 > new_side:
                    self.reverse_total += 1
                    rev_delta += 1
                st.cooldown_until = frame_idx + self.cooldown_frames

            st.side = new_side if new_side != 0 else prev_side

        return fwd_delta, rev_delta

    def _evict_stale(self, frame_idx: int) -> None:
        stale = [tid for tid, st in self._tracks.items() if frame_idx - st.last_frame > self.max_age]
        for tid in stale:
            del self._tracks[tid]

    def _signed_distance(self, cx: float, cy: float) -> float:
        dx = self.x2 - self.x1
        dy = self.y2 - self.y1
        length = math.hypot(dx, dy)
        if length == 0.0:
            return 0.0
        return (dx * (cy - self.y1) - dy * (cx - self.x1)) / length

    def _segment_t(self, cx: float, cy: float) -> float:
        dx = self.x2 - self.x1
        dy = self.y2 - self.y1
        denom = dx * dx + dy * dy
        if denom == 0.0:
            return 0.0
        return ((cx - self.x1) * dx + (cy - self.y1) * dy) / denom

    def _within_segment(self, cx: float, cy: float) -> bool:
        return 0.0 <= self._segment_t(cx, cy) <= 1.0

    def _quantize_side(self, dist: float, prev_side: int) -> int:
        if dist > self.hysteresis:
            return 1
        if dist < -self.hysteresis:
            return -1
        return prev_side


class TestLineCounter(unittest.TestCase):
    def test_forward_crossing(self) -> None:
        # Horizontal segment (0,0)-(100,0); positive side is above (cy > 0).
        counter = LineCounter(0, 0, 100, 0, hysteresis=2.0, cooldown_frames=5)
        seq: list[Detection] = [
            (1, 50, -20, 0),
            (1, 50, -10, 1),
            (1, 50, 10, 2),
        ]
        fwd, rev = counter.process(seq)
        self.assertEqual((fwd, rev), (1, 0))
        self.assertEqual(counter.forward_total, 1)

    def test_reverse_crossing(self) -> None:
        counter = LineCounter(0, 0, 100, 0, hysteresis=2.0, cooldown_frames=5)
        seq: list[Detection] = [
            (2, 50, 20, 0),
            (2, 50, 10, 1),
            (2, 50, -10, 2),
        ]
        fwd, rev = counter.process(seq)
        self.assertEqual((fwd, rev), (0, 1))
        self.assertEqual(counter.reverse_total, 1)

    def test_jitter_no_double_count(self) -> None:
        counter = LineCounter(0, 0, 100, 0, hysteresis=5.0, cooldown_frames=15)
        seq: list[Detection] = [
            (3, 50, -15, 0),
            (3, 50, 15, 1),  # forward cross
            (3, 50, -1, 2),  # back inside hysteresis band (keeps side +1)
            (3, 50, 1, 3),
            (3, 50, -15, 4),  # crossed back but still inside cooldown -> no second count
        ]
        counter.process(seq)
        self.assertEqual(counter.forward_total, 1)
        self.assertEqual(counter.reverse_total, 0)

    def test_crossing_outside_segment_bounds(self) -> None:
        # Segment (20,0)-(80,0); crossing at x=10 is off the finite segment.
        counter = LineCounter(20, 0, 80, 0, hysteresis=2.0, cooldown_frames=5)
        seq: list[Detection] = [
            (4, 10, -10, 0),
            (4, 10, 10, 1),
        ]
        fwd, rev = counter.process(seq)
        self.assertEqual((fwd, rev, counter.forward_total, counter.reverse_total), (0, 0, 0, 0))

    def test_stale_id_cleanup(self) -> None:
        counter = LineCounter(0, 0, 100, 0, hysteresis=2.0, cooldown_frames=5, max_age=3)
        counter.process([(5, 50, -10, 0)])
        self.assertIn(5, counter._tracks)
        counter.process([(99, 1, 1, 4)])  # advance frame; track 5 ages out
        self.assertNotIn(5, counter._tracks)
        # Reappearance is a fresh track; single crossing still counts once.
        fwd, rev = counter.process(
            [
                (5, 50, -10, 5),
                (5, 50, 10, 6),
            ]
        )
        self.assertEqual((fwd, rev), (1, 0))


if __name__ == "__main__":
    unittest.main()