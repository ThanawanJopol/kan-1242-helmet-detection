"""KAN-1242 round 11 prep: rebuild the Myanmar crop-and-classify dataset
using the FINE-TUNED vehicle detector (runs/vehicle_detector_v1/best,
test mAP50=0.75) instead of the zero-shot COCO "motorbike" class used in
section 6e/6f/build_detector_box_dataset.py. OOD locations were never used
in detector training, so they remain a valid, unseen holdout here too.

Same clip->split assignment, same labelling rule, same 160x160 crop size
and 20% padding as build_detector_box_dataset.py -- only the detector
(and therefore box quality) differs.

Usage:
  python build_finetuned_detector_dataset.py --out ../_raw_sources/classify_dataset_finetuned_detector
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import random
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
sys.path.insert(0, str(Path(r"C:\Users\Apo\Desktop\KAN_work\kan1242\era ml and integration")))

import torch
from PIL import Image

ROOT = Path(r"C:\Users\Apo\Desktop\KAN_work\kan1242")
ANNOT_DIR = ROOT / "_helmet_osf" / "annotation" / "annotation"
DOWNLOADS = Path(r"C:\Users\Apo\Downloads")
PARTS = ["part_1", "part_2", "part_3", "part_4", "part_5", "part_6", "part_7"]
DETECTOR_PATH = str(ROOT / "_raw_sources" / "runs" / "vehicle_detector_v1" / "best")

PAD_FRAC = 0.20
FRAMES_PER_TRACK = 3
SEED = 1242
MATCH_IOU = 0.3
DET_SCORE_FLOOR = 0.20

TRAINVAL_LOCATIONS = {"Mandalay_1", "Mandalay_2", "NyaungU_urban", "NyaungU_rural",
                      "Naypyitaw_1", "Naypyitaw_2", "Bago_urban", "Bago_rural"}
OOD_LOCATIONS = {"Pakokku_urban", "Pathein_rural", "Yangon_II", "Bago_highway"}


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


def main():
    global DET_SCORE_FLOOR
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--detector", type=str, default=DETECTOR_PATH,
                    help="path to a fine-tuned detector's best/ checkpoint "
                         "(default: vehicle_detector_v1, round 11-14's detector)")
    ap.add_argument("--score-floor", type=float, default=DET_SCORE_FLOOR,
                    help="post_process_object_detection threshold (default 0.20, "
                         "tuned for vehicle_detector_v1's score calibration)")
    args = ap.parse_args()
    DET_SCORE_FLOOR = args.score_floor

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    from era_ml.detector.common import load_model
    det_model, processor = load_model(args.detector)
    det_model.to(device).eval()
    vehicle_class_id = 0  # single-class "vehicle" model
    print("fine-tuned detector loaded:", args.detector)

    clip_to_part = build_clip_index()
    split_of_clip = compute_split_of_clip(clip_to_part)
    print(f"{len(clip_to_part)} clips total")

    for split in ("train", "val", "test", "ood"):
        for cls in ("helmet", "no_helmet"):
            (args.out / split / cls).mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    coverage = defaultdict(lambda: {"matched": 0, "missed": 0})
    open_zips = {}
    try:
        clips_all = sorted(split_of_clip)
        for ci, clip in enumerate(clips_all):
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
            det_cache = {}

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
                        det_cache[fid] = [(b, s) for b, s, l in zip(boxes, scores, labels_) if l == vehicle_class_id]

                    x, y, w, h = (float(row["x"]), float(row["y"]), float(row["w"]), float(row["h"]))
                    gt_box = (x, y, x + w, y + h)

                    best_iou, best_box = 0.0, None
                    for b, s in det_cache[fid]:
                        cur = iou(gt_box, tuple(b))
                        if cur > best_iou:
                            best_iou, best_box = cur, b

                    cls = label_to_class(row["label"])
                    fname = f"{clip}_{track_id}_{fid}.jpg"

                    if best_iou < MATCH_IOU or best_box is None:
                        coverage[split]["missed"] += 1
                        continue

                    bx0, by0, bx1, by1 = best_box
                    bw, bh = bx1 - bx0, by1 - by0
                    pad_x, pad_y = bw * PAD_FRAC, bh * PAD_FRAC
                    cx0 = max(0, int(bx0 - pad_x)); cy0 = max(0, int(by0 - pad_y))
                    cx1 = min(img.width, int(bx1 + pad_x)); cy1 = min(img.height, int(by1 + pad_y))
                    if cx1 <= cx0 or cy1 <= cy0:
                        coverage[split]["missed"] += 1
                        continue
                    crop = img.crop((cx0, cy0, cx1, cy1)).resize((160, 160), Image.BILINEAR)
                    out_path = args.out / split / cls / fname
                    crop.save(out_path, quality=90)
                    coverage[split]["matched"] += 1
                    manifest_rows.append({"file": str(out_path.relative_to(args.out)), "clip": clip,
                                          "split": split, "track_id": track_id, "frame_id": fid,
                                          "class": cls, "det_iou": round(best_iou, 3)})
            if ci % 50 == 0:
                print(f"[{ci}/{len(clips_all)}] clips processed, coverage so far: {dict(coverage)}")
    finally:
        for z in open_zips.values():
            z.close()

    with open(args.out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        w.writeheader()
        w.writerows(manifest_rows)
    with open(args.out / "build_summary.json", "w") as f:
        json.dump({k: dict(v) for k, v in coverage.items()}, f, indent=2)
    print("\n=== Final coverage ===")
    for split, d in coverage.items():
        total = d["matched"] + d["missed"]
        print(f"{split}: matched={d['matched']} missed={d['missed']} coverage={d['matched']/total:.3f}" if total else split)


if __name__ == "__main__":
    main()
