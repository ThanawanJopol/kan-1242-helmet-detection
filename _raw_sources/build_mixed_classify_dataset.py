"""Extend the HELMET-only crop-and-classify dataset with head-level crops from
the 4 original per-head detection datasets (CCTV, CVEnvision, Helmet4, Night2).

Rationale ("mix both data"): the HELMET/Myanmar classify dataset (built by
build_classify_dataset.py) only has VEHICLE-level crops from 12 roadside camera
installations. The 4 original head-detection sources already carry direct
per-head helmet/no_helmet labels and much more visual diversity (different
countries, cameras, lighting). Mixing them in:
  - adds training volume (addressing the overfitting seen in classify_v1-v3)
  - adds crop-scale diversity (tight head crops vs. loose vehicle crops),
    which should make the classifier more robust to whatever an upstream
    rider/vehicle detector actually hands it in production.

Vietnam ("Helmet Việt Nam") is deliberately EXCLUDED: its boxes are ~7x7px
median (elevated/overhead viewpoint, very distant riders) -- far too small to
produce a usable 160x160 crop (23x upsampling of a blurry patch).

Each extra source's own train/valid/test ROBOFLOW split is respected (these
were already deduplicated/leak-checked for the detection rounds), mapped
train->train, valid->val, test->test. None of them contribute to the OOD
split, which stays a pure "unseen HELMET camera location" holdout.

Label mapping reuses helmet/helmet/classes.json's aliases for consistency
with the detection pipeline.
"""
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

ROOT = Path(r"C:\Users\Apo\Desktop\KAN_work\kan1242")
SRC_DIR = ROOT / "_raw_sources"
HELMET_ONLY_DIR = SRC_DIR / "classify_dataset"
OUT_DIR = SRC_DIR / "classify_dataset_mixed"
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

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    print("Cloning HELMET-only classify_dataset as the base...")
    shutil.copytree(HELMET_ONLY_DIR, OUT_DIR)

    for split in ("train", "val", "test", "ood"):
        for cls in ("helmet", "no_helmet"):
            (OUT_DIR / split / cls).mkdir(parents=True, exist_ok=True)

    manifest_path = OUT_DIR / "manifest.csv"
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
                    out_path = OUT_DIR / out_split / cls / fname
                    crop.save(out_path, quality=90)
                    n_added += 1
                    manifest_rows.append({
                        "file": str(out_path.relative_to(OUT_DIR)), "clip": xml_path.stem,
                        "location": source_tag, "split": out_split, "track_id": "", "frame_id": "",
                        "label_raw": raw_label, "class": cls,
                    })
        print(f"{source_dir}: cumulative added so far = {n_added}")

    print(f"\nTotal extra crops added: {n_added} (skipped {n_skipped_unmapped} unmapped labels)")

    # append to the manifest copied over from the HELMET-only build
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
            summary[split][cls] = len(list((OUT_DIR / split / cls).glob("*.jpg")))
    print("\n=== Final mixed dataset summary ===")
    for split in ("train", "val", "test", "ood"):
        d = summary[split]
        print(f"{split}: helmet={d['helmet']} no_helmet={d['no_helmet']} total={d['helmet']+d['no_helmet']}")
    with (OUT_DIR / "build_summary.json").open("w") as f:
        json.dump({k: dict(v) for k, v in summary.items()}, f, indent=2)


if __name__ == "__main__":
    main()
