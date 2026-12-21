"""KAN-1242 round 11 prep: build a COCO-format vehicle-detector training set
from the HELMET (Myanmar) annotations, for fine-tuning D-FINE specifically on
this domain -- instead of the zero-shot COCO "motorbike" class used in
section 6e/6f, which produces loose/imprecise boxes (80-93% coverage at
IoU>=0.3, but far from tight).

Single class "vehicle". Same clip->split assignment as the classify dataset
(identical seed), same chosen-frames selection per track (first/middle/last)
to bound dataset size and avoid near-duplicate frame chaining -- but for
EVERY chosen frame, every track with a box AT THAT EXACT FRAME is included
as a separate annotation (not just the track that chose the frame), so the
detector sees the whole scene's vehicles, not one box per image.

OOD locations are excluded from detector training entirely (never touched),
same as the classify architecture's OOD holdout.

Usage:
  python build_vehicle_detector_dataset.py --out ../_raw_sources/detector_dataset_vehicle
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import random
import re
import zipfile
from collections import defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(r"C:\Users\Apo\Desktop\KAN_work\kan1242")
ANNOT_DIR = ROOT / "_helmet_osf" / "annotation" / "annotation"
DOWNLOADS = Path(r"C:\Users\Apo\Downloads")
PARTS = ["part_1", "part_2", "part_3", "part_4", "part_5", "part_6", "part_7"]

FRAMES_PER_TRACK = 3
SEED = 1242

TRAINVAL_LOCATIONS = {"Mandalay_1", "Mandalay_2", "NyaungU_urban", "NyaungU_rural",
                      "Naypyitaw_1", "Naypyitaw_2", "Bago_urban", "Bago_rural"}
OOD_LOCATIONS = {"Pakokku_urban", "Pathein_rural", "Yangon_II", "Bago_highway"}


def location_of(clip_name: str) -> str:
    return re.sub(r"_\d+$", "", clip_name)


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
    return split_of_clip  # OOD locations deliberately excluded


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    clip_to_part = build_clip_index()
    split_of_clip = compute_split_of_clip(clip_to_part)
    print(f"{len(split_of_clip)} trainval clips (OOD excluded)")

    img_dir = args.out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    (args.out / "annotations").mkdir(parents=True, exist_ok=True)

    coco = {"train": {"images": [], "annotations": []},
            "val": {"images": [], "annotations": []},
            "test": {"images": [], "annotations": []}}
    next_img_id = {"train": 1, "val": 1, "test": 1}
    next_ann_id = {"train": 1, "val": 1, "test": 1}

    open_zips = {}
    try:
        for ci, clip in enumerate(sorted(split_of_clip)):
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

            # union of chosen frames across every track in this clip
            frames_of_interest = set()
            for track_rows in tracks.values():
                frame_ids = sorted(int(r["frame_id"]) for r in track_rows)
                frames_of_interest.update(pick_frames_for_track(frame_ids))

            # every track's box at each frame of interest, grouped by frame
            boxes_by_frame = defaultdict(list)
            for track_rows in tracks.values():
                for r in track_rows:
                    fid = int(r["frame_id"])
                    if fid in frames_of_interest:
                        boxes_by_frame[fid].append(r)

            for fid, box_rows in boxes_by_frame.items():
                arcname = f"{part}/{clip}/{fid}.jpg"
                try:
                    data = z.read(arcname)
                except KeyError:
                    continue
                fname = f"{clip}_{fid}.jpg"
                out_path = img_dir / fname
                if not out_path.exists():
                    with open(out_path, "wb") as fo:
                        fo.write(data)
                img = Image.open(io.BytesIO(data))
                img_id = next_img_id[split]; next_img_id[split] += 1
                coco[split]["images"].append({"id": img_id, "file_name": fname,
                                              "width": img.width, "height": img.height})
                for r in box_rows:
                    x, y, w, h = float(r["x"]), float(r["y"]), float(r["w"]), float(r["h"])
                    if w <= 0 or h <= 0:
                        continue
                    ann_id = next_ann_id[split]; next_ann_id[split] += 1
                    coco[split]["annotations"].append({
                        "id": ann_id, "image_id": img_id, "category_id": 0,
                        "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0,
                    })
            if ci % 50 == 0:
                print(f"[{ci}/{len(split_of_clip)}] clips processed")
    finally:
        for z in open_zips.values():
            z.close()

    for split in ("train", "val", "test"):
        coco[split]["categories"] = [{"id": 0, "name": "vehicle"}]
        with (args.out / "annotations" / f"{split}.json").open("w") as f:
            json.dump(coco[split], f)
        print(f"{split}: {len(coco[split]['images'])} images, {len(coco[split]['annotations'])} boxes")

    with (args.out / "classes.json").open("w") as f:
        json.dump({"classes": ["vehicle"], "alert_classes": ["vehicle"]}, f, indent=2)
    print("Written to", args.out)


if __name__ == "__main__":
    main()
