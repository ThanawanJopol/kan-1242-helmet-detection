"""Build the motorcycle-helmet detection dataset (COCO format) from labelled folders.

Classes (helmet/classes.json): 0 helmet, 1 head_no_helmet. The alert class is head_no_helmet.
A rider is "with helmet" when a `helmet` box sits on the rider's head and "without helmet"
when a `head_no_helmet` box does. Motorcycles and persons are NOT trained here: ERA already
detects and tracks them, and helmet/rider association is done by rules (see
era_integration/core/rider_helmet_rules.py).

Sources are listed in a JSON file (see sources.example.json), one entry per labelled folder:
  name, path, format (voc | coco | yolo), license, group_regex (optional), names (yolo only)

  voc   <path>/*.jpg with a Pascal VOC .xml of the same stem (same folder or <path>/labels/)
  coco  <path>/annotations.json and <path>/images/
  yolo  <path>/images/*.jpg and <path>/labels/*.txt ("class cx cy w h", normalised), with names

Rules that protect the test set:
  * The split is by GROUP, never by image. A group is camera + day when group_regex matches
    (ERA snapshots are named cam_<id>_<epoch ms>.jpg), otherwise one image per group.
    The split is a hash of the group key, so it is the same on every run and every machine.
  * An image with no box of any class is kept as a hard negative (is_negative = true).
  * A label name that is neither an alias nor in "ignore" stops the build. Typos are caught
    here, not after a 6-hour training run.

Output (under --root):
  images/<source>/<stem>.jpg   resized to --max-side
  annotations/{train,val,test}.json   COCO format, boxes in pixels
  classes.json                 the class list the trainer reads
  manifest.csv                 file, split, group, source, license, sha256, boxes, classes
  sources.json                 counts per source and split, and warnings

Example:
  python helmet/build_dataset.py --sources helmet/sources.json --root ~/datasets/helmet_v1
  python -m era_ml.audit --data ~/datasets/helmet_v1 --out ~/datasets/helmet_v1/audit
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def stable_unit(key: str) -> float:
    """Stable number in [0, 1) for a key. Used for the fixed split."""
    return int(hashlib.sha256(key.encode()).hexdigest()[:12], 16) / float(16 ** 12)


def group_key(source: str, stem: str, regex: re.Pattern | None) -> str:
    """Camera + day for ERA snapshot names, else the image itself."""
    if regex:
        m = regex.search(stem)
        if m:
            parts = list(m.groups())
            if len(parts) >= 2 and parts[1].isdigit() and len(parts[1]) in (12, 13, 14):
                ts = int(parts[1])
                ts = ts / 1000 if len(parts[1]) >= 13 else ts  # epoch ms or s
                parts[1] = datetime.fromtimestamp(ts, timezone.utc).strftime("%Y%m%d")
            return f"{source}:" + "_".join(parts)
    return f"{source}:{stem}"


def assign_split(key: str, val_frac: float, test_frac: float) -> str:
    u = stable_unit("split:" + key)
    if u < val_frac:
        return "val"
    if u < val_frac + test_frac:
        return "test"
    return "train"


# ---------------------------------------------------------------- readers
# Each reader yields (image_path, [(label_name, x0, y0, x1, y1), ...], (w, h) or None).

def read_voc(path: Path):
    for img in sorted(p for p in path.rglob("*") if p.suffix.lower() in IMG_EXT):
        xml = next((c for c in (img.with_suffix(".xml"), path / "labels" / f"{img.stem}.xml") if c.is_file()), None)
        if xml is None:
            yield img, None, None  # no label file: unreviewed, not a negative
            continue
        root = ET.parse(xml).getroot()
        size = root.find("size")
        wh = (int(size.findtext("width")), int(size.findtext("height"))) if size is not None else None
        boxes = []
        for o in root.findall("object"):
            bb = o.find("bndbox")
            boxes.append((o.findtext("name", "").strip(), float(bb.findtext("xmin")), float(bb.findtext("ymin")),
                          float(bb.findtext("xmax")), float(bb.findtext("ymax"))))
        yield img, boxes, wh


def read_coco(path: Path):
    data = json.loads((path / "annotations.json").read_text())
    cats = {c["id"]: c["name"] for c in data["categories"]}
    per: dict[int, list] = defaultdict(list)
    for a in data["annotations"]:
        x, y, w, h = a["bbox"]
        per[a["image_id"]].append((cats[a["category_id"]], x, y, x + w, y + h))
    for im in data["images"]:
        yield path / "images" / im["file_name"], per.get(im["id"], []), (im.get("width"), im.get("height"))


def read_yolo(path: Path, names: list[str]):
    for img in sorted(p for p in (path / "images").rglob("*") if p.suffix.lower() in IMG_EXT):
        txt = path / "labels" / f"{img.stem}.txt"
        if not txt.is_file():
            yield img, None, None
            continue
        with Image.open(img) as im:
            w, h = im.size
        boxes = []
        for line in txt.read_text().splitlines():
            p = line.split()
            if len(p) != 5:
                continue
            c, cx, cy, bw, bh = int(p[0]), *map(float, p[1:])
            boxes.append((names[c], (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
        yield img, boxes, (w, h)


def read_source(src: dict):
    path = Path(src["path"]).expanduser()
    fmt = src["format"]
    if fmt == "voc":
        return read_voc(path)
    if fmt == "coco":
        return read_coco(path)
    if fmt == "yolo":
        return read_yolo(path, src["names"])
    raise SystemExit(f"unknown format {fmt!r} in source {src['name']}")


# ---------------------------------------------------------------- build

def build(sources: list[dict], root: Path, cfg: dict, val_frac: float, test_frac: float, max_side: int,
          min_box: int, min_boxes_eval: int) -> dict:
    classes = cfg["classes"]
    aliases = {k.lower(): v for k, v in cfg["aliases"].items()}
    ignore = {x.lower() for x in cfg.get("ignore", [])}
    root.mkdir(parents=True, exist_ok=True)
    splits = {s: {"images": [], "annotations": [],
                  "categories": [{"id": i, "name": c} for i, c in enumerate(classes)]}
              for s in ("train", "val", "test")}
    rows, stats, unknown = [], Counter(), Counter()
    img_id, ann_id = 1, 1
    for src in sources:
        regex = re.compile(src["group_regex"]) if src.get("group_regex") else None
        for img_path, boxes, wh in read_source(src):
            if boxes is None:
                stats["skipped_no_label_file"] += 1
                continue
            try:
                im = Image.open(img_path).convert("RGB")
            except Exception:
                stats["skipped_unreadable"] += 1
                continue
            w0, h0 = im.size
            if wh and wh[0] and wh[1] and (wh[0], wh[1]) != (w0, h0):
                stats["skipped_size_mismatch"] += 1  # label drawn on a different size or rotation
                continue
            kept = []
            for name, x0, y0, x1, y1 in boxes:
                key = name.lower()
                if key in ignore:
                    continue
                if key not in aliases:
                    unknown[name] += 1
                    continue
                x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w0, x1), min(h0, y1)
                if x1 - x0 < min_box or y1 - y0 < min_box:
                    stats["dropped_tiny_box"] += 1
                    continue
                kept.append((classes.index(aliases[key]), x0, y0, x1, y1))
            scale = min(1.0, max_side / max(w0, h0))
            if scale < 1.0:
                im = im.resize((round(w0 * scale), round(h0 * scale)), Image.LANCZOS)
            w, h = im.size
            dst = root / "images" / src["name"] / f"{img_path.stem}.jpg"
            dst.parent.mkdir(parents=True, exist_ok=True)
            im.save(dst, "JPEG", quality=92)
            gkey = group_key(src["name"], img_path.stem, regex)
            split = assign_split(gkey, val_frac, test_frac)
            rel = f"{src['name']}/{img_path.stem}.jpg"
            splits[split]["images"].append({"id": img_id, "file_name": rel, "width": w, "height": h,
                                            "is_negative": not kept})
            for c, x0, y0, x1, y1 in kept:
                bx0, by0, bx1, by1 = x0 * scale, y0 * scale, x1 * scale, y1 * scale
                splits[split]["annotations"].append({
                    "id": ann_id, "image_id": img_id, "category_id": c,
                    "bbox": [bx0, by0, bx1 - bx0, by1 - by0], "area": (bx1 - bx0) * (by1 - by0), "iscrowd": 0})
                ann_id += 1
            rows.append({"file": rel, "split": split, "group": gkey, "source": src["name"],
                         "license": src.get("license", ""), "sha256": hashlib.sha256(dst.read_bytes()).hexdigest(),
                         "boxes": len(kept), "classes": ";".join(sorted({classes[k[0]] for k in kept})) or "negative"})
            img_id += 1
    if unknown:
        raise SystemExit("Unknown label names (add them to aliases or ignore in classes.json): "
                         + json.dumps(dict(unknown)))
    if not rows:
        raise SystemExit("No images were built. Check the source paths and formats.")

    ann_dir = root / "annotations"
    ann_dir.mkdir(exist_ok=True)
    for s, d in splits.items():
        (ann_dir / f"{s}.json").write_text(json.dumps(d))
    (root / "classes.json").write_text(json.dumps(
        {"classes": classes, "alert_classes": cfg["alert_classes"]}, indent=2))
    with (root / "manifest.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    per_split, warnings = {}, []
    for s, d in splits.items():
        boxes = Counter(classes[a["category_id"]] for a in d["annotations"])
        per_split[s] = {"images": len(d["images"]), "negative_images": sum(1 for i in d["images"] if i["is_negative"]),
                        "boxes": dict(boxes)}
        if s in ("val", "test"):
            for c in classes:
                if boxes.get(c, 0) < min_boxes_eval:
                    warnings.append(f"{s} has {boxes.get(c, 0)} '{c}' boxes (< {min_boxes_eval}): "
                                    f"scores for this class are not reliable")
            if per_split[s]["negative_images"] == 0:
                warnings.append(f"{s} has no negative images: false-alarm rate cannot be measured")
    summary = {"splits": per_split, "stats": dict(stats), "groups": len({r["group"] for r in rows}),
               "warnings": warnings}
    (root / "sources.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--classes", type=Path, default=HERE / "classes.json")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--max-side", type=int, default=1280)
    ap.add_argument("--min-box", type=int, default=6, help="drop boxes smaller than this many pixels")
    ap.add_argument("--min-boxes-eval", type=int, default=50,
                    help="warn when val or test has fewer boxes of a class")
    args = ap.parse_args()
    cfg = json.loads(args.classes.read_text())
    summary = build(json.loads(args.sources.read_text()), args.root, cfg, args.val_frac, args.test_frac,
                    args.max_side, args.min_box, args.min_boxes_eval)
    print(json.dumps(summary, indent=2))
    if summary["warnings"]:
        print("\nWARNINGS:\n- " + "\n- ".join(summary["warnings"]), file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
