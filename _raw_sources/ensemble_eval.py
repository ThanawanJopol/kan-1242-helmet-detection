"""KAN-1242 round 12 stability check (suggestion #1 from the Jira thread):
rerun round 12's exact recipe (classify_dataset_mixed_finetuned_detector,
25 epochs, max-fpr 0.05) with 2 extra seeds, then test whether simple
soft-vote ensembling of the three models' probabilities closes the
remaining FPR gap, instead of just checking if a single seed gets lucky.

Usage:
  python ensemble_eval.py --models runs/classify_v12_jitter_finetuned_detector runs/classify_v12_seed7 runs/classify_v12_seed99 --out runs/classify_v12_ensemble
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

DATA = Path(r"C:\Users\Apo\Desktop\KAN_work\kan1242\_raw_sources\classify_dataset_mixed_finetuned_detector")
SWEEP = tuple(round(0.05 + 0.025 * i, 4) for i in range(37))
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
eval_tf = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


class CropDataset(Dataset):
    def __init__(self, split: str, data_dir: Path):
        self.items = []
        for cls, lab in (("helmet", 0), ("no_helmet", 1)):
            d = data_dir / split / cls
            for p in sorted(d.glob("*.jpg")):
                self.items.append((p, lab, p.name))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, lab, name = self.items[idx]
        img = Image.open(path).convert("RGB")
        return eval_tf(img), lab, name


def build_model():
    m = models.resnet18(weights=None)
    m.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(m.fc.in_features, 1))
    return m


@torch.no_grad()
def model_probs(model, loader, device):
    model.eval()
    out = {}
    labels_by_name = {}
    for x, y, names in loader:
        x = x.to(device)
        p = torch.sigmoid(model(x)).squeeze(1).cpu().tolist()
        for n, lab, pi in zip(names, y.tolist(), p):
            out[n] = pi
            labels_by_name[n] = lab
    return out, labels_by_name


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
        precision = tp / (tp + fp) if (tp + fp) else float("nan")
        fpr = fp / n_neg if n_neg else float("nan")
        rows.append({"threshold": t, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                     "precision": precision, "recall": recall, "fpr_on_normal": fpr})
    return rows


def pick_threshold(sweep_rows, max_fpr):
    ok = [r for r in sweep_rows if r["fpr_on_normal"] <= max_fpr]
    chosen = min(ok, key=lambda r: r["threshold"]) if ok else max(sweep_rows, key=lambda r: r["threshold"])
    return {"threshold": chosen["threshold"], "met": bool(ok),
            "fpr_on_normal": chosen["fpr_on_normal"], "recall": chosen["recall"]}


def ensemble_split(model_paths, split, device, data_dir):
    ds = CropDataset(split, data_dir)
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
    per_model_probs = []
    labels_by_name = None
    for mp in model_paths:
        model = build_model().to(device)
        model.load_state_dict(torch.load(mp / "best.pt", map_location=device))
        probs, labels_by_name = model_probs(model, loader, device)
        per_model_probs.append(probs)
    names = list(labels_by_name.keys())
    avg_probs = [sum(pm[n] for pm in per_model_probs) / len(per_model_probs) for n in names]
    labels = [labels_by_name[n] for n in names]
    return avg_probs, labels, names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=Path, nargs="+", required=True)
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--max-fpr", type=float, default=0.05)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, "ensembling:", [str(p) for p in args.models])

    val_probs, val_labels, _ = ensemble_split(args.models, "val", device, args.data)
    val_rows = sweep_metrics(val_probs, val_labels)
    rec = pick_threshold(val_rows, args.max_fpr)
    thr = rec["threshold"]
    print(f"val (ensemble): threshold={thr} recall={rec['recall']:.4f} fpr={rec['fpr_on_normal']:.4f} met={rec['met']}")

    results = {"val": rec}
    for split in ("test", "ood"):
        probs, labels, names = ensemble_split(args.models, split, device, args.data)
        rows = sweep_metrics(probs, labels)
        at_thr = next(r for r in rows if r["threshold"] == thr)
        n_pos, n_neg = sum(labels), len(labels) - sum(labels)
        metrics = {"split": split, "n_images": len(labels), "threshold": thr,
                   "precision": at_thr["precision"], "recall": at_thr["recall"],
                   "fpr_on_normal": at_thr["fpr_on_normal"], "n_helmet": n_neg, "n_no_helmet": n_pos}
        results[split] = metrics
        print(f"{split} (ensemble, 3-seed soft-vote): {json.dumps(metrics, indent=2)}")
        with (args.out / f"eval_{split}_metrics.json").open("w") as f:
            json.dump(metrics, f, indent=2)

    with (args.out / "ensemble_summary.json").open("w") as f:
        json.dump({"models": [str(p) for p in args.models], "max_fpr": args.max_fpr,
                   "chosen_threshold": thr, "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
