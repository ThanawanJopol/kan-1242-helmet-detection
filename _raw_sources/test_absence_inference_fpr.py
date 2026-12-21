"""Complementary check: for every ground-truth HELMET box (riders who ARE correctly helmeted),
does the model's 'helmet' prediction overlap it? If not, absence-inference would wrongly flag
a real helmet-wearer as a violation -- this is the false-alarm side of the same idea.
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
gt_helmet = defaultdict(list)
for a in ann["annotations"]:
    if cats[a["category_id"]] == "helmet":
        x, y, w, h = a["bbox"]
        gt_helmet[a["image_id"]].append((x, y, x + w, y + h))

pred_helmet = defaultdict(list)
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


total, wrongly_flagged = 0, 0
for iid, boxes in gt_helmet.items():
    preds = pred_helmet.get(iid, [])
    for gtb in boxes:
        total += 1
        overlapped = any(iou(gtb, p) >= 0.3 for p in preds)
        if not overlapped:
            wrongly_flagged += 1

print(f"total ground-truth HELMET boxes (real helmet-wearers): {total}")
print(f"wrongly flagged as 'no helmet' because the helmet wasn't detected: {wrongly_flagged}")
print(f"false-alarm rate on real helmet-wearers: {wrongly_flagged/total:.4f}")
