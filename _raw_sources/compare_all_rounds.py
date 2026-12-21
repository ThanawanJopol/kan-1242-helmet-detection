import json
from pathlib import Path

RUNS = Path(r"C:\Users\Apo\Desktop\KAN_work\kan1242\_raw_sources\runs")

# round number -> folder name (v4b is the round actually reported as "round 4")
ROUND_FOLDERS = {
    1: "helmet_v1", 2: "helmet_v2", 3: "helmet_v3", 4: "helmet_v4b",
    5: "helmet_v5", 6: "helmet_v6", 7: "helmet_v7", 8: "helmet_v8",
    9: "helmet_v9", 10: "helmet_v10",
}


def accuracy_from_image_level(il):
    n_normal = il["normal_images_alarmed"] / il["fpr_on_normal"] if il["fpr_on_normal"] else None
    # safer: reconstruct from metrics.json top-level image_level block (has normal_images at parent level)
    return None


def load_round(folder, split_dir):
    p = RUNS / folder / split_dir / "metrics.json"
    if not p.exists():
        return None
    m = json.load(open(p))
    il = m["image_level"]
    n_normal = il["normal_images"]
    hn = il["head_no_helmet"]
    n_threat = hn["threat_images"]
    recall = hn["tpr"]
    fpr = hn["fpr_on_normal"]
    acc = (n_normal * (1 - fpr) + n_threat * recall) / (n_normal + n_threat)
    return {"recall": recall, "fpr": fpr, "accuracy": acc, "n_normal": n_normal, "n_threat": n_threat}


print("=== Head-detection rounds (direct detection architecture) ===")
for r, folder in ROUND_FOLDERS.items():
    test = load_round(folder, "eval_test")
    ood = load_round(folder, "eval_ood_helmet4")
    line = f"round {r:2d} ({folder}): "
    if test:
        line += f"test(recall={test['recall']:.3f},fpr={test['fpr']:.3f},acc={test['accuracy']:.3f}) "
    if ood:
        line += f"OOD(recall={ood['recall']:.3f},fpr={ood['fpr']:.3f},acc={ood['accuracy']:.3f})"
    print(line)

print()
print("=== Crop-and-classify rounds (new architecture) ===")
CLASSIFY_RUNS = RUNS.parent / "runs"
for run in ["classify_v1", "classify_v2", "classify_v3"]:
    line = f"{run}: "
    for split in ["test", "ood"]:
        p = RUNS / run / f"eval_{split}" / "metrics.json"
        if not p.exists():
            continue
        m = json.load(open(p))
        correct = m["n_helmet"] * (1 - m["fpr_on_normal"]) + m["n_no_helmet"] * m["recall"]
        acc = correct / (m["n_helmet"] + m["n_no_helmet"])
        line += f"{split}(recall={m['recall']:.3f},fpr={m['fpr_on_normal']:.3f},acc={acc:.3f}) "
    print(line)
