"""Build a crop-and-classify dataset from the HELMET (Myanmar/OSF) source.

The HELMET dataset's annotation boxes are per-VEHICLE (track_id = one
motorcycle), with compound labels like "DHelmetP1NoHelmetP2Helmet" encoding
the helmet status of the driver (D) and up to 3 passengers (P1/P2/P3).

This script crops each annotated vehicle box (with padding) out of its frame
image and assigns it a single binary label:
    - "no_helmet"  if ANY occupant substring contains "NoHelmet"
    - "helmet"     if every occupant is wearing a helmet

Images are read directly out of the downloaded part_*.zip archives (no full
extraction needed). Clips are split by LOCATION (camera installation site),
not just by clip, so that:
    - train/val/test come from 4 locations (Mandalay_1, Mandalay_2,
      NyaungU_urban, Naypyitaw_1), split at the CLIP level to avoid
      same-track/near-duplicate-frame leakage across splits.
    - a held-out OOD split comes from 3 entirely unseen locations
      (Pakokku_urban, Pathein_rural, Yangon_II), mirroring the project's
      established "hold out a whole source" OOD methodology, adapted to
      hold out whole camera installations instead of whole datasets.
"""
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
OUT_DIR = ROOT / "_raw_sources" / "classify_dataset"

PAD_FRAC = 0.20  # pad each side by 20% of box size
FRAMES_PER_TRACK = 3  # first / middle / last
SEED = 1242

TRAINVAL_LOCATIONS = {"Mandalay_1", "Mandalay_2", "NyaungU_urban", "NyaungU_rural",
                      "Naypyitaw_1", "Naypyitaw_2", "Bago_urban", "Bago_rural"}
OOD_LOCATIONS = {"Pakokku_urban", "Pathein_rural", "Yangon_II", "Bago_highway"}


def location_of(clip_name: str) -> str:
    return re.sub(r"_\d+$", "", clip_name)


def label_to_class(label: str) -> str:
    return "no_helmet" if "NoHelmet" in label else "helmet"


def build_clip_index():
    """Map clip_name -> zip part, by listing each zip's top-level dirs."""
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


def main():
    random.seed(SEED)
    clip_to_part = build_clip_index()
    print(f"Found {len(clip_to_part)} clips across {len(PARTS)} zip parts")

    # bucket clips by location
    loc_clips = defaultdict(list)
    for clip in clip_to_part:
        loc_clips[location_of(clip)].append(clip)

    missing_locs = (TRAINVAL_LOCATIONS | OOD_LOCATIONS) - set(loc_clips)
    if missing_locs:
        print("WARNING: expected locations not found:", missing_locs)

    # clip-level split within trainval locations (70/15/15)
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
    ood_clips = sorted(c for loc in OOD_LOCATIONS for c in loc_clips.get(loc, []))
    for c in ood_clips:
        split_of_clip[c] = "ood"

    print(f"trainval clips: {n} (train={n_train}, val={n_val}, test={n - n_train - n_val})")
    print(f"ood clips: {len(ood_clips)}")

    for split in ("train", "val", "test", "ood"):
        for cls in ("helmet", "no_helmet"):
            (OUT_DIR / split / cls).mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    open_zips = {}
    try:
        n_crops = 0
        clips_to_process = sorted(split_of_clip)
        for ci, clip in enumerate(clips_to_process):
            part = clip_to_part[clip]
            if part not in open_zips:
                open_zips[part] = zipfile.ZipFile(DOWNLOADS / f"{part}.zip")
            z = open_zips[part]
            split = split_of_clip[clip]
            loc = location_of(clip)

            annot_path = ANNOT_DIR / f"{clip}.csv"
            if not annot_path.exists():
                continue
            with open(annot_path) as f:
                rows = list(csv.DictReader(f))
            tracks = defaultdict(list)
            for row in rows:
                tracks[row["track_id"]].append(row)

            # cache opened frame images for this clip (many tracks share frames)
            frame_cache = {}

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
                    x, y, w, h = (float(row["x"]), float(row["y"]), float(row["w"]), float(row["h"]))
                    pad_x, pad_y = w * PAD_FRAC, h * PAD_FRAC
                    x0 = max(0, int(x - pad_x))
                    y0 = max(0, int(y - pad_y))
                    x1 = min(img.width, int(x + w + pad_x))
                    y1 = min(img.height, int(y + h + pad_y))
                    if x1 <= x0 or y1 <= y0:
                        continue
                    crop = img.crop((x0, y0, x1, y1)).resize((160, 160), Image.BILINEAR)
                    cls = label_to_class(row["label"])
                    fname = f"{clip}_{track_id}_{fid}.jpg"
                    out_path = OUT_DIR / split / cls / fname
                    crop.save(out_path, quality=90)
                    n_crops += 1
                    manifest_rows.append({
                        "file": str(out_path.relative_to(OUT_DIR)),
                        "clip": clip, "location": loc, "split": split,
                        "track_id": track_id, "frame_id": fid, "label_raw": row["label"],
                        "class": cls,
                    })
            if ci % 50 == 0:
                print(f"[{ci}/{len(clips_to_process)}] clips processed, {n_crops} crops so far")
    finally:
        for z in open_zips.values():
            z.close()

    with open(OUT_DIR / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        w.writeheader()
        w.writerows(manifest_rows)

    # summary
    summary = defaultdict(lambda: defaultdict(int))
    for row in manifest_rows:
        summary[row["split"]][row["class"]] += 1
    print("\n=== Summary ===")
    for split in ("train", "val", "test", "ood"):
        d = summary[split]
        print(f"{split}: helmet={d['helmet']} no_helmet={d['no_helmet']} total={d['helmet']+d['no_helmet']}")

    with open(OUT_DIR / "build_summary.json", "w") as f:
        json.dump({k: dict(v) for k, v in summary.items()}, f, indent=2)


if __name__ == "__main__":
    main()
