"""KAN-1242 round 12 prep: mix fine-tuned-detector-box Myanmar crops into
the full 5-source recipe -- the best recipe found in section 6f (round 8's
data-mixing fix), rebuilt with the fine-tuned vehicle detector
(runs/vehicle_detector_v1, test mAP50=0.75) instead of the zero-shot COCO
"motorbike" class used in round 8.

Identical to build_mixed_detector_dataset.py except the HELMET/Myanmar base
is classify_dataset_finetuned_detector instead of classify_dataset_detector.
"""
import argparse
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

ROOT = Path(r"C:\Users\Apo\Desktop\KAN_work\kan1242")
SRC_DIR = ROOT / "_raw_sources"
CLASSES_JSON = ROOT / "helmet" / "helmet" / "classes.json"

PAD_FRAC = 0.20
CROP_SIZE = (160, 160)

EXTRA_SOURCES = [
    ("rf_motorcycle_helmet_v2", "cctv"),
    ("rf_bike_helmet_cvenvision_v1", "cvenvision"),
    ("rf_helmet4_v9", "helmet4"),
    ("rf_night2_v3", "night2"),
]
SPLIT_MAP = {"train": "train", "valid": "val", "test": "test"}


def load_aliases():
    cfg = json.loads(CLASSES_JSON.read_text())
    return cfg["aliases"], set(cfg["ignore"])


def main():
    aliases, ignore = load_aliases()

    ap = argparse.ArgumentParser()
    ap.add_argument("--helmet-detector-dir", type=Path,
                    default=SRC_DIR / "classify_dataset_finetuned_detector",
                    help="Myanmar crop-and-classify base, built by "
                         "build_finetuned_detector_dataset.py (default: round 11-14's)")
    ap.add_argument("--out", type=Path,
                    default=SRC_DIR / "classify_dataset_mixed_finetuned_detector")
    args = ap.parse_args()
    helmet_detector_dir = args.helmet_detector_dir
    out_dir = args.out

    if out_dir.exists():
        shutil.rmtree(out_dir)
    print("Cloning the Myanmar fine-tuned-detector-box dataset as the base...")
    shutil.copytree(helmet_detector_dir, out_dir)

    for split in ("train", "val", "test", "ood"):
        for cls in ("helmet", "no_helmet"):
            (out_dir / split / cls).mkdir(parents=True, exist_ok=True)

    manifest_path = out_dir / "manifest.csv"
    manifest_rows = []

    n_added = 0
    n_skipped_unmapped = 0
    for source_dir, source_tag in EXTRA_SOURCES:
        base = SRC_DIR / source_dir
        for rf_split, out_split in SPLIT_MAP.items():
            split_dir = base / rf_split
            if not split_dir.exists():
                continue
            xml_files = sorted(split_dir.glob("*.xml"))
            for xml_path in xml_files:
                img_path = xml_path.with_suffix(".jpg")
                if not img_path.exists():
                    continue
                try:
                    root = ET.parse(xml_path).getroot()
                except ET.ParseError:
                    continue
                objs = root.findall("object")
                if not objs:
                    continue
                img = None
                for i, obj in enumerate(objs):
                    raw_label = obj.find("name").text
                    key = raw_label.strip().lower()
                    if key in ignore or raw_label in ignore:
                        continue
                    mapped = aliases.get(key) or aliases.get(raw_label)
                    if mapped is None:
                        n_skipped_unmapped += 1
                        continue
                    cls = "helmet" if mapped == "helmet" else "no_helmet"
                    b = obj.find("bndbox")
                    x0b, y0b = float(b.find("xmin").text), float(b.find("ymin").text)
                    x1b, y1b = float(b.find("xmax").text), float(b.find("ymax").text)
                    w, h = x1b - x0b, y1b - y0b
                    if w <= 0 or h <= 0:
                        continue
                    if img is None:
                        img = Image.open(img_path).convert("RGB")
                    pad_x, pad_y = w * PAD_FRAC, h * PAD_FRAC
                    x0 = max(0, int(x0b - pad_x))
                    y0 = max(0, int(y0b - pad_y))
                    x1 = min(img.width, int(x1b + pad_x))
                    y1 = min(img.height, int(y1b + pad_y))
                    if x1 <= x0 or y1 <= y0:
                        continue
                    crop = img.crop((x0, y0, x1, y1)).resize(CROP_SIZE, Image.BILINEAR)
                    fname = f"{source_tag}_{xml_path.stem}_{i}.jpg"
                    out_path = out_dir / out_split / cls / fname
                    crop.save(out_path, quality=90)
                    n_added += 1
                    manifest_rows.append({
                        "file": str(out_path.relative_to(out_dir)), "clip": xml_path.stem,
                        "location": source_tag, "split": out_split, "track_id": "", "frame_id": "",
                        "label_raw": raw_label, "class": cls,
                    })
        print(f"{source_dir}: cumulative added so far = {n_added}")

    print(f"\nTotal extra crops added: {n_added} (skipped {n_skipped_unmapped} unmapped labels)")

    import csv
    with manifest_path.open("a", newline="") as f:
        fieldnames = ["file", "clip", "location", "split", "track_id", "frame_id", "label_raw", "class"]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        for row in manifest_rows:
            w.writerow(row)

    from collections import defaultdict
    summary = defaultdict(lambda: defaultdict(int))
    for split in ("train", "val", "test", "ood"):
        for cls in ("helmet", "no_helmet"):
            summary[split][cls] = len(list((out_dir / split / cls).glob("*.jpg")))
    print("\n=== Final mixed fine-tuned-detector dataset summary ===")
    for split in ("train", "val", "test", "ood"):
        d = summary[split]
        print(f"{split}: helmet={d['helmet']} no_helmet={d['no_helmet']} total={d['helmet']+d['no_helmet']}")
    with (out_dir / "build_summary.json").open("w") as f:
        json.dump({k: dict(v) for k, v in summary.items()}, f, indent=2)


if __name__ == "__main__":
    main()
