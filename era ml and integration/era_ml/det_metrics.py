"""Detection metrics for ERA object detectors (helmet, weapon, any new class list).

Generalised from scripts/kan1008/metrics.py in the ERA repo: the class list and the
alert classes are arguments, not constants.

* coco_ap            COCO mAP50 and mAP50-95, per class (pycocotools, BSD licence)
* threshold_metrics  precision and recall per class at ONE stated score threshold
                     (greedy match, IoU >= 0.5, same class), a confusion matrix at the
                     same threshold (rows predicted, columns true, last = background),
                     and image-level alarm rates
* image_level        alarm rate on threat images, false-alarm rate on normal images, and
                     the precision at an ASSUMED threat share (default 5 percent). The
                     share is a scenario, not a measurement from any camera.

Predictions are dicts: {"image_id", "boxes" (N,4 xyxy pixels), "scores" (N), "labels" (N)}.
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import numpy as np


def coco_ap(ann_file: Path, preds: list[dict], classes: list[str]) -> dict:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    empty = {"map50": 0.0, "map": 0.0, "per_class": {c: {"map50": 0.0, "map": 0.0} for c in classes}}
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(ann_file))
    dets = []
    for p in preds:
        for (x0, y0, x1, y1), s, l in zip(p["boxes"], p["scores"], p["labels"]):
            dets.append({"image_id": int(p["image_id"]), "category_id": int(l),
                         "bbox": [float(x0), float(y0), float(x1 - x0), float(y1 - y0)], "score": float(s)})
    if not dets or not gt.getAnnIds():
        return empty
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(dets)
        ev = COCOeval(gt, dt, "bbox")
        ev.params.catIds = list(range(len(classes)))
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    prec = ev.eval["precision"]  # [T, R, K, A, M]

    def ap(k=None, t=None):
        p = prec[:, :, :, 0, -1]
        if t is not None:
            p = p[t:t + 1]
        if k is not None:
            p = p[:, :, k:k + 1]
        p = p[p > -1]
        return float(p.mean()) if p.size else 0.0

    return {"map50": ap(t=0), "map": ap(),
            "per_class": {c: {"map50": ap(k, 0), "map": ap(k)} for k, c in enumerate(classes)}}


def gt_by_image(ann_file: Path) -> dict:
    data = json.loads(Path(ann_file).read_text())
    gts: dict[int, list] = {i["id"]: [] for i in data["images"]}
    for a in data["annotations"]:
        x, y, w, h = a["bbox"]
        gts[a["image_id"]].append((a["category_id"], np.array([x, y, x + w, y + h])))
    return gts


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x0 = np.maximum(a[:, None, 0], b[None, :, 0]); y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2]); y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


def threshold_metrics(ann_file: Path, preds: list[dict], thr: float, classes: list[str],
                      alert_classes: list[str] | None = None, iou_thr: float = 0.5,
                      threat_share: float = 0.05) -> dict:
    """Per-class P and R, confusion matrix and image-level alarm rates at one threshold."""
    gts = gt_by_image(ann_file)
    nc = len(classes)
    tp = np.zeros(nc); fp = np.zeros(nc); npos = np.zeros(nc)
    cm = np.zeros((nc + 1, nc + 1), dtype=int)  # rows predicted, cols true, last = background
    img_rows = []
    for p in preds:
        keep = np.asarray(p["scores"]) >= thr
        pb = np.asarray(p["boxes"]).reshape(-1, 4)[keep]
        ps = np.asarray(p["scores"])[keep]
        pl = np.asarray(p["labels"]).astype(int)[keep]
        g = gts[p["image_id"]]
        gl = np.array([c for c, _ in g], dtype=int)
        gb = np.array([b for _, b in g]).reshape(-1, 4)
        for c in gl:
            npos[c] += 1
        # Same-class greedy match for precision and recall.
        for c in range(nc):
            pi = np.where(pl == c)[0]; gi = np.where(gl == c)[0]
            pi = pi[np.argsort(-ps[pi])]
            used: set[int] = set()
            ious = iou_matrix(pb[pi], gb[gi])
            for r in range(len(pi)):
                best, bj = iou_thr, -1
                for j in range(len(gi)):
                    if j not in used and ious[r, j] >= best:
                        best, bj = ious[r, j], j
                if bj >= 0:
                    used.add(bj); tp[c] += 1
                else:
                    fp[c] += 1
        # Class-agnostic match for the confusion matrix.
        ious = iou_matrix(pb, gb)
        used_g: set[int] = set(); used_p: set[int] = set()
        for r in np.argsort(-ps):
            if len(gb) == 0:
                break
            cand = [(ious[r, j], j) for j in range(len(gb)) if j not in used_g and ious[r, j] >= iou_thr]
            if cand:
                _, j = max(cand)
                used_g.add(j); used_p.add(int(r))
                cm[pl[r], gl[j]] += 1
        for r in range(len(pb)):
            if r not in used_p:
                cm[pl[r], nc] += 1
        for j in range(len(gb)):
            if j not in used_g:
                cm[nc, gl[j]] += 1
        img_rows.append({"image_id": p["image_id"], "true": set(gl.tolist()), "pred": set(pl.tolist())})
    per_class = {}
    for k, c in enumerate(classes):
        P = tp[k] / (tp[k] + fp[k]) if tp[k] + fp[k] else 0.0
        R = tp[k] / npos[k] if npos[k] else 0.0
        per_class[c] = {"precision": float(P), "recall": float(R), "tp": int(tp[k]), "fp": int(fp[k]),
                        "gt_boxes": int(npos[k])}
    alert_ids = [classes.index(c) for c in (alert_classes or classes)]
    return {"threshold": thr, "per_class": per_class, "confusion_matrix": cm.tolist(),
            "image_level": image_level(img_rows, classes, alert_ids, threat_share)}


def image_level(rows: list[dict], classes: list[str], alert_ids: list[int], threat_share: float = 0.05) -> dict:
    """Image-level alarm rates.

    A "normal" image has no box of any alert class. TPR(g): share of images that contain
    group g and get an alarm of g. FPR(g): share of normal images that get an alarm of g.
    Precision at the mix: s*TPR / (s*TPR + (1-s)*FPR), s = threat_share (ASSUMED scenario).
    """
    alert = set(alert_ids)
    normal = [r for r in rows if not (r["true"] & alert)]
    out = {"normal_images": len(normal), "threat_share": threat_share,
           "note": "threat_share is an assumed scenario, not measured on any camera"}
    groups = [(classes[k], {k}) for k in alert_ids] + [("any_alert", alert)]
    for name, cls in groups:
        pos = [r for r in rows if r["true"] & cls]
        tpr = sum(1 for r in pos if r["pred"] & cls) / len(pos) if pos else 0.0
        fpr = sum(1 for r in normal if r["pred"] & cls) / len(normal) if normal else 0.0
        num = threat_share * tpr
        den = num + (1 - threat_share) * fpr
        out[name] = {"threat_images": len(pos), "tpr": tpr, "fpr_on_normal": fpr,
                     "normal_images_alarmed": sum(1 for r in normal if r["pred"] & cls),
                     "precision_at_mix": (num / den if den else 0.0) if normal else None}
    return out


def summarize(ann_file: Path, preds: list[dict], thr: float, classes: list[str],
              alert_classes: list[str] | None = None) -> dict:
    ap_m = coco_ap(ann_file, preds, classes)
    thr_m = threshold_metrics(ann_file, preds, thr, classes, alert_classes)
    out = {"map50": ap_m["map50"], "map50_95": ap_m["map"], **thr_m}
    for c in classes:
        out["per_class"][c].update({"map50": ap_m["per_class"][c]["map50"],
                                    "map50_95": ap_m["per_class"][c]["map"]})
    return out
