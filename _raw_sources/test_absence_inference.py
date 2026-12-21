"""Empirical test of the 'absence inference' idea: for every ground-truth no-helmet box in the
OOD test set, check whether the model's 'helmet'-class predictions happen to overlap that exact
location. If they don't, 'no helmet detected here' would correctly flag the violation; if they
do, the model is (wrongly) seeing a helmet where there isn't one, and absence-inference would
miss it just like direct detection does.
"""
import csv
import json
from pathlib import Path
from collections import defaultdict

RUN = Path(r"C:\Users\Apo\Desktop\KAN_work\kan1242\_raw_sources\runs\helmet_v10\eval_ood_helmet4")
DATA = Path(r"C:\Users\Apo\Desktop\KAN_work\kan1242\_raw_sources\dataset_ood_helmet4")
THR = json.loads((Path(r"C:\Users\Apo\Desktop\KAN_work\kan1242\_raw_sources\runs\helmet_v10\eval_val") / "recommended_threshold.json").read_text())["threshold"]

ann = json.loads((DATA / "annotations" / "test.json").read_text())
cats = {c["id"]: c["name"] for c in ann["categories"]}
gt_no_helmet = defaultdict(list)  # image_id -> [bbox xyxy]
for a in ann["annotations"]:
    if cats[a["category_id"]] == "head_no_helmet":
        x, y, w, h = a["bbox"]
        gt_no_helmet[a["image_id"]].append((x, y, x + w, y + h))

by_name = {img["file_name"]: img["id"] for img in ann["images"]}
pred_helmet = defaultdict(list)  # image_id -> [bbox xyxy]
with (RUN / "predictions.csv").open() as f:
    for row in csv.DictReader(f):
        if row["class"] == "helmet" and float(row["score"]) >= THR:
            iid = int(row["image_id"])
            pred_helmet[iid].append((float(row["x0"]), float(row["y0"]), float(row["x1"]), float(row["y1"])))


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    aa = (a[2] - a[0]) * (a[3] - a[1]); ab = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (aa + ab - inter + 1e-9)


total_boxes, correctly_inferred = 0, 0
for iid, boxes in gt_no_helmet.items():
    preds = pred_helmet.get(iid, [])
    for gtb in boxes:
        total_boxes += 1
        overlapped = any(iou(gtb, p) >= 0.3 for p in preds)
        if not overlapped:
            correctly_inferred += 1

print(f"threshold used: {THR}")
print(f"total ground-truth no-helmet boxes: {total_boxes}")
print(f"correctly inferred as 'no helmet' by absence (no overlapping helmet prediction): {correctly_inferred}")
print(f"absence-inference box-level recall: {correctly_inferred/total_boxes:.4f}")
print(f"(direct-detection box-level recall was: 0.0020 for comparison)")
