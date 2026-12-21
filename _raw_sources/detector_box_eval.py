"""KAN-1242 Process 1 step 2: replace ground-truth vehicle boxes with a real
detector's boxes, on val/test/ood, and re-run the already-trained
crop-and-classify model (round 4) to see how much the reported numbers
depend on the ground-truth box (the gap flagged in the report, section 6d
and section 9 item 2).

Detector: D-FINE nano (Apache-2.0, COCO-only weights, ustc-community/dfine-nano-coco)
-- same model already used and licence-vetted for the head-detector rounds
in this ticket (era_ml/detector/common.py). Used here zero-shot (no
fine-tuning): COCO class 3 "motorbike" is the closest available class to
this ticket's vehicle (motorcycle).

Reuses the exact same clip -> split assignment as build_classify_dataset.py
(same SEED, same location sets), so val/test/ood here are identical sets of
instances to the ones already reported -- this is a fair substitution, not
a different test.

For every annotated vehicle instance (track_id, frame_id) in val/test/ood:
  - run the detector on the full frame once (cached per frame)
  - take the highest-IoU "motorbike" detection against the ground-truth box
  - if IoU >= MATCH_IOU: crop that DETECTED box (same padding as training)
    and keep the instance's existing helmet/no_helmet label
  - else: count as a detector miss (excluded from the classify re-score,
    reported separately as a detection-coverage number)

Usage:
  python detector_box_eval.py --model runs/classify_v4/best.pt --out runs/classify_v4/eval_detector_boxes
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import random
import re
import zipfile
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("USE_TF", "0")

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

ROOT = Path(r"C:\Users\Apo\Desktop\KAN_work\kan1242")
ANNOT_DIR = ROOT / "_helmet_osf" / "annotation" / "annotation"
DOWNLOADS = Path(r"C:\Users\Apo\Downloads")
PARTS = ["part_1", "part_2", "part_3", "part_4", "part_5", "part_6", "part_7"]

PAD_FRAC = 0.20
FRAMES_PER_TRACK = 3
SEED = 1242
MATCH_IOU = 0.3
MOTORBIKE_CLASS_ID = 3
DET_SCORE_FLOOR = 0.20

TRAINVAL_LOCATIONS = {"Mandalay_1", "Mandalay_2", "NyaungU_urban", "NyaungU_rural",
                      "Naypyitaw_1", "Naypyitaw_2", "Bago_urban", "Bago_rural"}
OOD_LOCATIONS = {"Pakokku_urban", "Pathein_rural", "Yangon_II", "Bago_highway"}

SWEEP = tuple(round(0.05 + 0.025 * i, 4) for i in range(37))
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
eval_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def location_of(clip_name: str) -> str:
    return re.sub(r"_\d+$", "", clip_name)


def label_to_class(label: str) -> str:
    return "no_helmet" if "NoHelmet" in label else "helmet"


def build_clip_index():
    clip_to_part = {}
    for part in PARTS:
        zpath = DOWNLOADS / f"{part}.zip"
        with zipfile.ZipFile(zpath) as z:
            dirs = set(n.split("/")[1] for n in z.namelist() if n.count("/") >= 1 and n.split("/")[1])
        for d in dirs:
            clip_to_part[d] = part
    return clip_to_part


def pick_frames_for_track(frame_ids_sorted, k=FRAMES_PER_TRACK):
    n = len(frame_ids_sorted)
    if n <= k:
        return frame_ids_sorted
    idxs = sorted(set(round(i * (n - 1) / (k - 1)) for i in range(k)))
    return [frame_ids_sorted[i] for i in idxs]


def compute_split_of_clip(clip_to_part):
    random.seed(SEED)
    loc_clips = defaultdict(list)
    for clip in clip_to_part:
        loc_clips[location_of(clip)].append(clip)
    trainval_clips = sorted(c for loc in TRAINVAL_LOCATIONS for c in loc_clips.get(loc, []))
    random.shuffle(trainval_clips)
    n = len(trainval_clips)
    n_train = int(n * 0.70)
    n_val = int(n * 0.15)
    split_of_clip = {}
    for c in trainval_clips[:n_train]:
        split_of_clip[c] = "train"
    for c in trainval_clips[n_train:n_train + n_val]:
        split_of_clip[c] = "val"
    for c in trainval_clips[n_train + n_val:]:
        split_of_clip[c] = "test"
    for loc in OOD_LOCATIONS:
        for c in loc_clips.get(loc, []):
            split_of_clip[c] = "ood"
    return split_of_clip


def iou(a, b):
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    inter = iw * ih
    area_a = max(0, ax1 - ax0) * max(0, ay1 - ay0)
    area_b = max(0, bx1 - bx0) * max(0, by1 - by0)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def build_classify_model():
    m = models.resnet18(weights=None)
    m.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(m.fc.in_features, 1))
    return m


def sweep_metrics(probs, labels):
    rows = []
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    for t in SWEEP:
        tp = fp = fn = tn = 0
        for p, y in zip(probs, labels):
            pred = 1 if p >= t else 0
            if y == 1 and pred == 1: tp += 1
            elif y == 1 and pred == 0: fn += 1
            elif y == 0 and pred == 1: fp += 1
            else: tn += 1
        recall = tp / n_pos if n_pos else float("nan")
        fpr = fp / n_neg if n_neg else float("nan")
        rows.append({"threshold": t, "tp": tp, "fp": fp, "fn": fn, "tn": tn, "recall": recall, "fpr_on_normal": fpr})
    return rows


def metrics_at(rows, thr):
    at_thr = min(rows, key=lambda r: abs(r["threshold"] - thr))
    return {"threshold": at_thr["threshold"], "recall": at_thr["recall"], "fpr_on_normal": at_thr["fpr_on_normal"],
            "tp": at_thr["tp"], "fp": at_thr["fp"], "fn": at_thr["fn"], "tn": at_thr["tn"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True, help="trained classify best.pt")
    ap.add_argument("--threshold", type=float, required=True, help="the model's recommended threshold (from its eval_val)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--splits", nargs="+", default=["val", "test", "ood"])
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    from transformers import DFineForObjectDetection, AutoImageProcessor
    det_model = DFineForObjectDetection.from_pretrained("ustc-community/dfine-nano-coco").to(device).eval()
    processor = AutoImageProcessor.from_pretrained("ustc-community/dfine-nano-coco")
    print("detector loaded: ustc-community/dfine-nano-coco (zero-shot, class 'motorbike')")

    clf_model = build_classify_model().to(device)
    clf_model.load_state_dict(torch.load(args.model, map_location=device))
    clf_model.eval()
    print("classifier loaded:", args.model)

    clip_to_part = build_clip_index()
    split_of_clip = compute_split_of_clip(clip_to_part)
    print(f"{len(clip_to_part)} clips total")

    open_zips = {}
    results = {s: {"matched": 0, "missed": 0, "probs": [], "labels": [], "names": []} for s in args.splits}

    try:
        clips_wanted = sorted(c for c, s in split_of_clip.items() if s in args.splits)
        for ci, clip in enumerate(clips_wanted):
            split = split_of_clip[clip]
            part = clip_to_part[clip]
            if part not in open_zips:
                open_zips[part] = zipfile.ZipFile(DOWNLOADS / f"{part}.zip")
            z = open_zips[part]

            annot_path = ANNOT_DIR / f"{clip}.csv"
            if not annot_path.exists():
                continue
            with open(annot_path) as f:
                rows = list(csv.DictReader(f))
            tracks = defaultdict(list)
            for row in rows:
                tracks[row["track_id"]].append(row)

            frame_cache = {}
            det_cache = {}  # frame_id -> list of (box_xyxy, score) for class motorbike

            for track_id, track_rows in tracks.items():
                track_rows.sort(key=lambda r: int(r["frame_id"]))
                frame_ids = [int(r["frame_id"]) for r in track_rows]
                chosen = set(pick_frames_for_track(frame_ids))
                for row in track_rows:
                    fid = int(row["frame_id"])
                    if fid not in chosen:
                        continue
                    if fid not in frame_cache:
                        arcname = f"{part}/{clip}/{fid}.jpg"
                        try:
                            data = z.read(arcname)
                        except KeyError:
                            frame_cache[fid] = None
                            continue
                        frame_cache[fid] = Image.open(io.BytesIO(data)).convert("RGB")
                    img = frame_cache[fid]
                    if img is None:
                        continue

                    if fid not in det_cache:
                        enc = processor(images=[img], return_tensors="pt").to(device)
                        with torch.no_grad():
                            out = det_model(**enc)
                        target_sizes = torch.tensor([img.size[::-1]], device=device)
                        res = processor.post_process_object_detection(
                            out, threshold=DET_SCORE_FLOOR, target_sizes=target_sizes)[0]
                        boxes, scores, labels_ = res["boxes"].cpu().tolist(), res["scores"].cpu().tolist(), res["labels"].cpu().tolist()
                        det_cache[fid] = [(b, s) for b, s, l in zip(boxes, scores, labels_) if l == MOTORBIKE_CLASS_ID]

                    x, y, w, h = (float(row["x"]), float(row["y"]), float(row["w"]), float(row["h"]))
                    gt_box = (x, y, x + w, y + h)

                    dets = det_cache[fid]
                    best_iou, best_box = 0.0, None
                    for b, s in dets:
                        cur = iou(gt_box, tuple(b))
                        if cur > best_iou:
                            best_iou, best_box = cur, b

                    cls = label_to_class(row["label"])
                    fname = f"{clip}_{track_id}_{fid}.jpg"

                    if best_iou < MATCH_IOU or best_box is None:
                        results[split]["missed"] += 1
                        continue

                    bx0, by0, bx1, by1 = best_box
                    bw, bh = bx1 - bx0, by1 - by0
                    pad_x, pad_y = bw * PAD_FRAC, bh * PAD_FRAC
                    cx0 = max(0, int(bx0 - pad_x)); cy0 = max(0, int(by0 - pad_y))
                    cx1 = min(img.width, int(bx1 + pad_x)); cy1 = min(img.height, int(by1 + pad_y))
                    if cx1 <= cx0 or cy1 <= cy0:
                        results[split]["missed"] += 1
                        continue
                    crop = img.crop((cx0, cy0, cx1, cy1)).resize((160, 160), Image.BILINEAR)
                    x_t = eval_tf(crop).unsqueeze(0).to(device)
                    with torch.no_grad():
                        prob = torch.sigmoid(clf_model(x_t)).item()
                    results[split]["matched"] += 1
                    results[split]["probs"].append(prob)
                    results[split]["labels"].append(0 if cls == "helmet" else 1)
                    results[split]["names"].append(fname)

            if ci % 20 == 0:
                print(f"[{ci}/{len(clips_wanted)}] clips processed "
                      f"({ {s: results[s]['matched'] for s in args.splits} } matched so far)")
    finally:
        for z in open_zips.values():
            z.close()

    report = {}
    for split in args.splits:
        r = results[split]
        total = r["matched"] + r["missed"]
        coverage = r["matched"] / total if total else float("nan")
        entry = {"instances_total": total, "detector_matched": r["matched"], "detector_missed": r["missed"],
                  "detection_coverage": coverage}
        if r["probs"]:
            rows = sweep_metrics(r["probs"], r["labels"])
            m = metrics_at(rows, args.threshold)
            entry["classify_on_detected_boxes"] = m
            with (args.out / f"{split}_predictions.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["file_name", "true_label", "prob_no_helmet"])
                for n, y, p in zip(r["names"], r["labels"], r["probs"]):
                    w.writerow([n, y, f"{p:.5f}"])
        report[split] = entry
        print(f"\n=== {split} ===")
        print(json.dumps(entry, indent=2))

    with (args.out / "detector_box_report.json").open("w") as f:
        json.dump({"detector": "ustc-community/dfine-nano-coco (zero-shot, class 'motorbike', score_floor=%.2f, match_iou=%.2f)" % (DET_SCORE_FLOOR, MATCH_IOU),
                   "classifier": str(args.model), "threshold": args.threshold, "results": report}, f, indent=2)
    print("\nWritten:", args.out / "detector_box_report.json")


if __name__ == "__main__":
    main()
