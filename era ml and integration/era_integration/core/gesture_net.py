"""Criminal / threat gesture classifier for ERA: model, preprocessing and runtime wrapper.

ONE file, no ERA imports. The training code (gesture/train.py) imports this same file, so the
model that is trained is byte-for-byte the model that runs in ERA. To use it in ERA, copy the
file to ERA's core/ folder unchanged.

Input: a window of body keypoints in COCO-17 order for one tracked person (and, optionally,
the nearest other person, so that two-person actions such as fighting can be seen).
    window shape (T, P, 17, 3), last axis = x pixels, y pixels, confidence 0..1, P = 2.

Checkpoint (torch.save, loadable with weights_only=True): the same keys ERA's other
classifiers use, plus the window settings:
    {"model_state", "classes", "alert_classes", "window", "persons", "fps", "version", "threshold"}
"""
from __future__ import annotations

import time
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

NUM_JOINTS = 17
# COCO-17 left/right pairs, used to flip a window horizontally.
FLIP_PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]
CONF_MIN = 0.30
FEATS_PER_JOINT = 5  # x, y, vx, vy, confidence


def _valid_mean(points: np.ndarray, conf: np.ndarray) -> Optional[np.ndarray]:
    ok = conf > CONF_MIN
    return points[ok].mean(axis=0) if ok.any() else None


def center_and_scale(kp0: np.ndarray) -> Tuple[np.ndarray, float]:
    """Window-level centre and scale of person 0. kp0: (T, 17, 3).

    Centre = median hip midpoint (fallback: mean of confident joints). Scale = median
    shoulder-to-hip distance (fallback: a third of the confident-joint height). Both are
    constant over the window, so the motion of the whole body stays visible to the model.
    """
    centres, torsos = [], []
    for f in kp0:
        hips = _valid_mean(f[[11, 12], :2], f[[11, 12], 2])
        sho = _valid_mean(f[[5, 6], :2], f[[5, 6], 2])
        if hips is not None:
            centres.append(hips)
            if sho is not None:
                torsos.append(float(np.linalg.norm(sho - hips)))
    if centres:
        centre = np.median(np.stack(centres), axis=0)
    else:
        allp = kp0.reshape(-1, 3)
        m = _valid_mean(allp[:, :2], allp[:, 2])
        if m is None:
            return np.zeros(2, dtype=np.float32), 1.0
        centre = m
    if torsos:
        scale = float(np.median(torsos))
    else:
        allp = kp0.reshape(-1, 3)
        ok = allp[:, 2] > CONF_MIN
        scale = float(np.ptp(allp[ok, 1]) / 3.0) if ok.sum() > 1 else 1.0
    return centre.astype(np.float32), max(scale, 1e-3)


def normalize_window(kp: np.ndarray) -> np.ndarray:
    """(T, P, 17, 3) raw keypoints -> (T, P*17*5) float32 features.

    Person 0 sets the centre and scale for all persons, so the geometry between two people is
    kept. Joints with confidence below 0.05 are zeroed. Velocity = frame-to-frame position change.
    """
    kp = np.asarray(kp, dtype=np.float32)
    t, p = kp.shape[:2]
    centre, scale = center_and_scale(kp[:, 0])
    pos = (kp[..., :2] - centre) / scale
    conf = kp[..., 2:3]
    pos = np.where(conf > 0.05, pos, 0.0)
    vel = np.zeros_like(pos)
    vel[1:] = pos[1:] - pos[:-1]
    vel = np.where((conf > 0.05) & (np.roll(conf, 1, axis=0) > 0.05), vel, 0.0)
    vel[0] = 0.0
    feat = np.concatenate([pos, vel, conf], axis=-1)  # (T, P, 17, 5)
    return feat.reshape(t, p * NUM_JOINTS * FEATS_PER_JOINT).astype(np.float32)


class GestureNet(nn.Module):
    """Small temporal CNN over keypoint features. About 130k parameters: runs on CPU."""

    def __init__(self, num_classes: int, persons: int = 2, hidden: int = 96, dropout: float = 0.3):
        super().__init__()
        c_in = persons * NUM_JOINTS * FEATS_PER_JOINT
        self.net = nn.Sequential(
            nn.Conv1d(c_in, hidden, 5, padding=2), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, 5, padding=2), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, 3, padding=1), nn.BatchNorm1d(hidden), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, T, C)
        h = self.net(x.transpose(1, 2))
        h = torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)
        return self.head(h)


def save_checkpoint(path, model: GestureNet, classes: List[str], alert_classes: List[str], window: int,
                    persons: int, fps: float, threshold: float, version: str = "gesture-v1") -> None:
    torch.save({"model_state": model.state_dict(), "classes": list(classes), "alert_classes": list(alert_classes),
                "window": int(window), "persons": int(persons), "fps": float(fps), "threshold": float(threshold),
                "version": version}, path)


def load_checkpoint(path, device: str = "cpu") -> Tuple[GestureNet, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = GestureNet(len(ckpt["classes"]), ckpt["persons"])
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, {k: v for k, v in ckpt.items() if k != "model_state"}


class GestureClassifier:
    """Runtime wrapper for ERA: rolling window per tracked person, threshold, votes, cooldown.

    Call update() once per processed frame per tracked person. It returns an alert dict
    {"camera_id", "track_id", "class", "score", "ts"} or None. It never raises: any error
    returns None (ERA convention: a classifier must not stop the stream).
    """

    def __init__(self, checkpoint: str, device: str = "cpu", threshold: Optional[float] = None,
                 min_consecutive: int = 2, cooldown_s: float = 10.0, stride: Optional[int] = None,
                 idle_s: float = 30.0):
        self.model, self.meta = load_checkpoint(checkpoint, device)
        self.device = device
        self.classes: List[str] = self.meta["classes"]
        self.alert_classes: List[str] = self.meta["alert_classes"]
        self.window: int = self.meta["window"]
        self.persons: int = self.meta["persons"]
        self.threshold = float(threshold if threshold is not None else self.meta["threshold"])
        self.min_consecutive = min_consecutive
        self.cooldown_s = cooldown_s
        self.stride = stride or max(1, self.window // 2)
        self.idle_s = idle_s
        self._buf: Dict[tuple, deque] = {}
        self._since: Dict[tuple, int] = {}
        self._hits: Dict[tuple, Dict[str, int]] = {}
        self._last_alert: Dict[tuple, float] = {}
        self._last_seen: Dict[tuple, float] = {}

    @torch.inference_mode()
    def predict_window(self, window_kp: np.ndarray) -> Dict[str, float]:
        x = torch.from_numpy(normalize_window(window_kp)).unsqueeze(0).to(self.device)
        probs = torch.softmax(self.model(x), dim=1)[0].cpu().tolist()
        return dict(zip(self.classes, probs))

    def update(self, camera_id, track_id, kp: np.ndarray, partner_kp: Optional[np.ndarray] = None,
               ts: Optional[float] = None) -> Optional[dict]:
        """kp, partner_kp: (17, 3) arrays in pixels. partner_kp = nearest other person or None."""
        try:
            ts = time.time() if ts is None else ts
            key = (camera_id, track_id)
            frame = np.zeros((self.persons, NUM_JOINTS, 3), dtype=np.float32)
            frame[0] = kp
            if self.persons > 1 and partner_kp is not None:
                frame[1] = partner_kp
            buf = self._buf.setdefault(key, deque(maxlen=self.window))
            buf.append(frame)
            self._last_seen[key] = ts
            self._since[key] = self._since.get(key, 0) + 1
            if len(buf) < self.window or self._since[key] < self.stride:
                return None
            self._since[key] = 0
            probs = self.predict_window(np.stack(buf))
            best_cls = max(self.alert_classes, key=lambda c: probs[c])
            hits = self._hits.setdefault(key, {c: 0 for c in self.alert_classes})
            for c in self.alert_classes:
                hits[c] = hits[c] + 1 if probs[c] >= self.threshold else 0
            if hits[best_cls] >= self.min_consecutive and ts - self._last_alert.get(key, -1e18) >= self.cooldown_s:
                self._last_alert[key] = ts
                return {"camera_id": camera_id, "track_id": track_id, "class": best_cls,
                        "score": round(probs[best_cls], 4), "ts": ts}
            return None
        except Exception:  # fail-open
            return None

    def prune(self, now: Optional[float] = None) -> int:
        """Drop buffers of tracks not seen for idle_s seconds. Call about once a minute."""
        now = time.time() if now is None else now
        gone = [k for k, t in self._last_seen.items() if now - t > self.idle_s]
        for k in gone:
            for d in (self._buf, self._since, self._hits, self._last_alert, self._last_seen):
                d.pop(k, None)
        return len(gone)
