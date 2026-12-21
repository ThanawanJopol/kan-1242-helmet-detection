"""Runtime wrapper for a fine-tuned D-FINE detector (helmet, weapon) inside ERA. No Ultralytics.

Same pattern as ERA's other detectors: lazy singleton per model directory, fail-open
(any error -> empty list), thresholds from env/config. Model directory = the `best/` folder
written by era_ml.detector.train (HF save_pretrained format).

    det = get_hf_detector("/models/helmet_v1", threshold=0.5)
    boxes = det.detect(frame_bgr)   # [(x1, y1, x2, y2, class_name, score), ...]
"""
from __future__ import annotations

import threading
from typing import Dict, List, Optional, Tuple

import numpy as np

_LOCK = threading.Lock()
_CACHE: Dict[str, "HFDetector"] = {}


class HFDetector:
    def __init__(self, model_dir: str, threshold: float = 0.5, device: Optional[str] = None, max_side: int = 960):
        import torch
        from transformers import AutoImageProcessor, AutoModelForObjectDetection
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoImageProcessor.from_pretrained(model_dir)
        self.model = AutoModelForObjectDetection.from_pretrained(model_dir).to(self.device).eval()
        self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}
        self.threshold, self.max_side = threshold, max_side

    def detect(self, frame_bgr: np.ndarray, threshold: Optional[float] = None) -> List[Tuple[float, float, float, float, str, float]]:
        try:
            from PIL import Image
            thr = self.threshold if threshold is None else threshold
            rgb = frame_bgr[:, :, ::-1]
            img = Image.fromarray(np.ascontiguousarray(rgb))
            h, w = rgb.shape[:2]
            inputs = self.processor(images=img, return_tensors="pt").to(self.device)
            with self.torch.inference_mode():
                out = self.model(**inputs)
            res = self.processor.post_process_object_detection(out, threshold=thr, target_sizes=[(h, w)])[0]
            return [(*[float(v) for v in b.tolist()], self.id2label[int(l)], float(s))
                    for b, l, s in zip(res["boxes"], res["labels"], res["scores"])]
        except Exception:
            return []


def get_hf_detector(model_dir: str, threshold: float = 0.5, device: Optional[str] = None) -> Optional[HFDetector]:
    """Singleton per model_dir. Returns None if the model cannot be loaded (caller must handle)."""
    with _LOCK:
        if model_dir not in _CACHE:
            try:
                _CACHE[model_dir] = HFDetector(model_dir, threshold, device)
            except Exception:
                return None
        return _CACHE[model_dir]
