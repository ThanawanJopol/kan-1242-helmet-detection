"""Motorcycle helmet rule for ERA: turn per-frame detections into a stable "rider without helmet" alert.

No ERA imports, no torch. Input per processed frame:
    motorcycles: list of (x1, y1, x2, y2)            from ERA's existing vehicle detector
    heads:       list of (x1, y1, x2, y2, cls, score) from the helmet detector (cls in {"helmet","head_no_helmet"})
A head belongs to a motorcycle when its centre is inside the motorcycle box widened by 10% and lies in
the upper 70% of that box (riders sit above the bike). Alert when a rider's head is "head_no_helmet"
in >= min_hits of the last `window` frames, then silent for cooldown_s for that track.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

Box = Tuple[float, float, float, float]


def head_on_bike(head: Box, bike: Box, widen: float = 0.10, upper: float = 0.70) -> bool:
    cx, cy = (head[0] + head[2]) / 2, (head[1] + head[3]) / 2
    w, h = bike[2] - bike[0], bike[3] - bike[1]
    return (bike[0] - widen * w <= cx <= bike[2] + widen * w) and (bike[1] - widen * h <= cy <= bike[1] + upper * h)


@dataclass
class HelmetAlert:
    camera_id: str
    bike_track: int
    riders_without_helmet: int
    riders_total: int
    score: float
    ts: float


class RiderHelmetMonitor:
    def __init__(self, window: int = 6, min_hits: int = 4, cooldown_s: float = 60.0, min_score: float = 0.5,
                 idle_s: float = 30.0):
        self.window, self.min_hits, self.cooldown_s, self.min_score, self.idle_s = window, min_hits, cooldown_s, min_score, idle_s
        self._hist: Dict[Tuple[str, int], deque] = {}
        self._last_alert: Dict[Tuple[str, int], float] = {}
        self._seen: Dict[Tuple[str, int], float] = {}

    def update(self, camera_id: str, bike_tracks: Dict[int, Box], heads: Sequence[Tuple[float, float, float, float, str, float]],
               ts: float) -> List[HelmetAlert]:
        """bike_tracks: {track_id: box}. Returns alerts raised on this frame (usually empty)."""
        out: List[HelmetAlert] = []
        for tid, bike in bike_tracks.items():
            mine = [h for h in heads if h[5] >= self.min_score and head_on_bike(h[:4], bike)]
            bad = [h for h in mine if h[4] == "head_no_helmet"]
            key = (camera_id, tid)
            hist = self._hist.setdefault(key, deque(maxlen=self.window))
            hist.append((len(bad), len(mine), max([h[5] for h in bad], default=0.0)))
            self._seen[key] = ts
            hits = sum(1 for b, _, _ in hist if b > 0)
            if hits >= self.min_hits and ts - self._last_alert.get(key, -1e18) >= self.cooldown_s:
                self._last_alert[key] = ts
                out.append(HelmetAlert(camera_id, tid, max(b for b, _, _ in hist), max(m for _, m, _ in hist),
                                       max(s for _, _, s in hist), ts))
        return out

    def prune(self, now: float) -> int:
        gone = [k for k, t in self._seen.items() if now - t > self.idle_s]
        for k in gone:
            for d in (self._hist, self._last_alert, self._seen):
                d.pop(k, None)
        return len(gone)
