"""KAN-1242 Process 1 step 3: elevated-view test for the crop-and-classify
architecture, using "Helmet Viet Nam" (source 6, CC BY 4.0), per the
decision: use it anyway, reporting it as a degraded/small-box test.

This source's own boxes are HEAD-level (too small, ~7x7px median, to crop
directly -- the report's reason for excluding it from training). To still
get a vehicle-level crop-and-classify test from it: detect the VEHICLE
("motorbike") with the same zero-shot D-FINE detector used in
detector_box_eval.py (much bigger than a single head, even at this
elevated/overhead viewpoint), then derive the vehicle's helmet/no_helmet
label from the heads whose CENTER POINT falls inside the detected vehicle
box (no_helmet if any contained head is "No Helmet", helmet if all
contained heads are "Helmet"). A detected vehicle box with zero contained
heads is skipped (can't be labelled, not a usable instance).

This pools all 3 of the dataset's own splits (train/valid/test) together,
since every one of them is equally "never seen in training" for this
ticket's classify models -- the whole source is the OOD elevated-view set.

Usage:
  python elevated_view_eval.py --model ../_raw_sources/runs/classify_v4/best.pt --threshold 0.85 --out ../_raw_sources/runs/classify_v4/eval_elevated_view
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("USE_TF", "0")

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

ROOT = Path(r"C:\Users\Apo\Desktop\KAN_work\kan1242\_raw_sources\rf_helmet_vietnam_v1")
SPLITS = ("train", "valid", "test")
PAD_FRAC = 0.20
MOTORBIKE_CLASS_ID = 3
DET_SCORE_FLOOR = 0.20
SWEEP = tuple(round(0.05 + 0.025 * i, 4) for i in range(37))
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
eval_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def build_classify_model():
    m = models.resnet18(weights=None)
    m.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(m.fc.in_features, 1))
    return m


def parse_voc(xml_path: Path):
    """Returns list of (xmin, ymin, xmax, ymax, label)."""
    root = ET.parse(xml_path).getroot()
    boxes = []
    for obj in root.findall("object"):
        name = obj.findtext("name")
        bb = obj.find("bndbox")
        xmin, ymin = float(bb.findtext("xmin")), float(bb.findtext("ymin"))
        xmax, ymax = float(bb.findtext("xmax")), float(bb.findtext("ymax"))
        boxes.append((xmin, ymin, xmax, ymax, name))
    return boxes


def center_in_box(head, veh):
    hx0, hy0, hx1, hy1, _ = head
    cx, cy = (hx0 + hx1) / 2, (hy0 + hy1) / 2
    vx0, vy0, vx1, vy1 = veh
    return vx0 <= cx <= vx1 and vy0 <= cy <= vy1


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--threshold", type=float, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    from transformers import DFineForObjectDetection, AutoImageProcessor
    det_model = DFineForObjectDetection.from_pretrained("ustc-community/dfine-nano-coco").to(device).eval()
    processor = AutoImageProcessor.from_pretrained("ustc-community/dfine-nano-coco")

    clf_model = build_classify_model().to(device)
    clf_model.load_state_dict(torch.load(args.model, map_location=device))
    clf_model.eval()
    print("models loaded")

    images = []
    for split in SPLITS:
        d = ROOT / split
        if not d.exists():
            continue
        images.extend(sorted(d.glob("*.jpg")))
    print(f"{len(images)} images across {SPLITS}")

    probs, labels, names = [], [], []
    n_no_vehicle_detected = 0
    n_vehicle_no_head = 0
    box_sizes = []
    skip_count = 0

    for i, img_path in enumerate(images):
        xml_path = img_path.with_suffix(".xml")
        if not xml_path.exists():
            skip_count += 1
            continue
        heads = parse_voc(xml_path)
        if not heads:
            continue
        img = Image.open(img_path).convert("RGB")

        enc = processor(images=[img], return_tensors="pt").to(device)
        with torch.no_grad():
            out = det_model(**enc)
        target_sizes = torch.tensor([img.size[::-1]], device=device)
        res = processor.post_process_object_detection(
            out, threshold=DET_SCORE_FLOOR, target_sizes=target_sizes)[0]
        veh_boxes = [b for b, l in zip(res["boxes"].cpu().tolist(), res["labels"].cpu().tolist()) if l == MOTORBIKE_CLASS_ID]
        if not veh_boxes:
            n_no_vehicle_detected += 1
            continue

        for vb in veh_boxes:
            contained = [h for h in heads if center_in_box(h, vb)]
            if not contained:
                n_vehicle_no_head += 1
                continue
            cls = "no_helmet" if any(h[4] == "No Helmet" for h in contained) else "helmet"
            vx0, vy0, vx1, vy1 = vb
            vw, vh = vx1 - vx0, vy1 - vy0
            box_sizes.append((vw, vh))
            pad_x, pad_y = vw * PAD_FRAC, vh * PAD_FRAC
            cx0 = max(0, int(vx0 - pad_x)); cy0 = max(0, int(vy0 - pad_y))
            cx1 = min(img.width, int(vx1 + pad_x)); cy1 = min(img.height, int(vy1 + pad_y))
            if cx1 <= cx0 or cy1 <= cy0:
                continue
            crop = img.crop((cx0, cy0, cx1, cy1)).resize((160, 160), Image.BILINEAR)
            x_t = eval_tf(crop).unsqueeze(0).to(device)
            with torch.no_grad():
                prob = torch.sigmoid(clf_model(x_t)).item()
            probs.append(prob)
            labels.append(0 if cls == "helmet" else 1)
            names.append(f"{img_path.stem}_v{len(probs)}.jpg")

        if i % 200 == 0:
            print(f"[{i}/{len(images)}] images processed, {len(probs)} vehicle instances so far")

    report = {
        "n_images_scanned": len(images),
        "n_images_no_xml": skip_count,
        "n_images_no_vehicle_detected": n_no_vehicle_detected,
        "n_vehicle_detections_with_no_contained_head": n_vehicle_no_head,
        "n_vehicle_instances_labelled": len(probs),
        "median_vehicle_box_wh": None,
    }
    if box_sizes:
        ws = sorted(w for w, h in box_sizes)
        hs = sorted(h for w, h in box_sizes)
        report["median_vehicle_box_wh"] = [ws[len(ws) // 2], hs[len(hs) // 2]]

    if probs:
        rows = sweep_metrics(probs, labels)
        at_thr = min(rows, key=lambda r: abs(r["threshold"] - args.threshold))
        report["classify_at_threshold"] = {"threshold": at_thr["threshold"], "recall": at_thr["recall"],
                                           "fpr_on_normal": at_thr["fpr_on_normal"], "tp": at_thr["tp"],
                                           "fp": at_thr["fp"], "fn": at_thr["fn"], "tn": at_thr["tn"],
                                           "n_helmet": labels.count(0), "n_no_helmet": labels.count(1)}
        with (args.out / "predictions.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["file_name", "true_label", "prob_no_helmet"])
            for n, y, p in zip(names, labels, probs):
                w.writerow([n, y, f"{p:.5f}"])

    with (args.out / "elevated_view_report.json").open("w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
