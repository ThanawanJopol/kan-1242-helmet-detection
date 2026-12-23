"""KAN-1242 round 9: same as train_classifier.py, but with BOX-JITTER
AUGMENTATION added to training -- the standard fix for a crop-and-classify
pipeline whose downstream classifier must tolerate an upstream detector's
imprecise box, applied directly to round 4's original full 5-source
dataset (classify_dataset_mixed, ground-truth boxes, full volume/diversity),
rather than replacing or extending the training data with a different box
source (rounds 7 and 8, both of which lost recall rather than gaining
robustness).

RandomAffine(scale, translate) applied to the saved 160x160 crop BEFORE
normalization simulates what a real detector's box would have produced:
a looser/tighter and shifted crop of the same vehicle. Eval-time transforms
are unchanged (the crop as detected/ground-truth is used as-is).

Usage:
  python train_classifier_jitter.py --epochs 25 --out runs/classify_v9_jitter
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

DATA = Path(r"C:\Users\Apo\Desktop\KAN_work\kan1242\_raw_sources\classify_dataset_mixed")
SWEEP = tuple(round(0.05 + 0.025 * i, 4) for i in range(37))

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Box-jitter augmentation: simulate a real detector's looser/tighter, shifted
# box around the same vehicle. scale 0.7-1.35 covers both a tighter box
# (zoom in, as if the detector's box undershot) and a looser box (zoom out,
# as if it overshot); translate 0.15 covers a shifted box centre.
train_tf = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomAffine(degrees=0, translate=(0.15, 0.15), scale=(0.7, 1.35), fill=114),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])
eval_tf = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


class CropDataset(Dataset):
    def __init__(self, split: str, tf, data_dir: Path = DATA):
        self.tf = tf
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
        return self.tf(img), lab, name


def build_model():
    m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    m.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(m.fc.in_features, 1))
    return m


def run_inference(model, loader, device):
    model.eval()
    probs, labels, names = [], [], []
    with torch.no_grad():
        for x, y, n in loader:
            x = x.to(device)
            p = torch.sigmoid(model(x)).squeeze(1).cpu().tolist()
            probs.extend(p); labels.extend(y.tolist()); names.extend(n)
    return probs, labels, names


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
    return {"threshold": chosen["threshold"], "max_fpr": max_fpr, "met": bool(ok),
            "fpr_on_normal": chosen["fpr_on_normal"], "recall": chosen["recall"], "chosen_on": "val"}


def write_eval_report(out: Path, split: str, probs, labels, names, thr: float, max_fpr: float):
    out.mkdir(parents=True, exist_ok=True)
    rows = sweep_metrics(probs, labels)
    with (out / "threshold_sweep.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["threshold", "precision", "recall", "fpr_on_normal", "tp", "fp", "fn", "tn"])
        for r in rows:
            w.writerow([r["threshold"], f"{r['precision']:.4f}", f"{r['recall']:.4f}",
                        f"{r['fpr_on_normal']:.4f}", r["tp"], r["fp"], r["fn"], r["tn"]])
    at_thr = next(r for r in rows if r["threshold"] == thr)
    cm = [[at_thr["tn"], at_thr["fn"]], [at_thr["fp"], at_thr["tp"]]]
    with (out / "confusion_matrix.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["predicted\\true", "helmet", "no_helmet"])
        w.writerow(["helmet"] + cm[0])
        w.writerow(["no_helmet"] + cm[1])
    metrics = {"split": split, "n_images": len(labels), "threshold": thr,
               "precision": at_thr["precision"], "recall": at_thr["recall"],
               "fpr_on_normal": at_thr["fpr_on_normal"],
               "n_helmet": labels.count(0), "n_no_helmet": labels.count(1)}
    with (out / "metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)
    if split == "val":
        rec = pick_threshold(rows, max_fpr)
        with (out / "recommended_threshold.json").open("w") as f:
            json.dump(rec, f, indent=2)
    with (out / "predictions.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file_name", "true_label", "prob_no_helmet"])
        for n, y, p in zip(names, labels, probs):
            w.writerow([n, y, f"{p:.5f}"])
    return metrics


def write_provenance(out: Path, args, split: str, thr: float):
    import subprocess, hashlib
    try:
        rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                                      stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        rev = "no-git-repo"
    model_path = Path(args.out) / "best.pt"
    sha = hashlib.sha256(model_path.read_bytes()).hexdigest() if model_path.exists() else "unknown"
    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    with (out / "provenance.json").open("w") as f:
        json.dump({"model": str(model_path), "model_sha256": sha, "git_revision": rev,
                   "split": split, "threshold": thr, "device": device, "seed": args.seed,
                   "data": str(args.data), "epochs": args.epochs, "max_fpr": args.max_fpr,
                   "architecture": "resnet18 (ImageNet-pretrained) + binary head, crop-and-classify, box-jitter augmented"}, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-fpr", type=float, default=0.05)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--seed", type=int, default=1242,
                    help="seeds torch/numpy/random for weight init, data shuffling "
                         "and augmentation draws, so seed-stability reruns are reproducible")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    print("data dir:", args.data)
    print("seed:", args.seed)

    train_ds = CropDataset("train", train_tf, args.data)
    val_ds = CropDataset("val", eval_tf, args.data)
    test_ds = CropDataset("test", eval_tf, args.data)
    ood_ds = CropDataset("ood", eval_tf, args.data)
    print(f"train={len(train_ds)} val={len(val_ds)} test={len(test_ds)} ood={len(ood_ds)}")

    n_pos = sum(1 for _, lab, _ in train_ds.items if lab == 1)
    n_neg = len(train_ds) - n_pos
    pos_weight = torch.tensor([n_neg / n_pos], device=device)
    print(f"train class balance: helmet={n_neg} no_helmet={n_pos}, pos_weight={pos_weight.item():.3f}")

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers)
    test_loader = DataLoader(test_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers)
    ood_loader = DataLoader(ood_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers)

    model = build_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_score = -1.0
    best_epoch = -1
    history = []
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for x, y, _ in train_loader:
            x, y = x.to(device), y.float().to(device)
            opt.zero_grad()
            out = model(x).squeeze(1)
            loss = loss_fn(out, y)
            loss.backward()
            opt.step()
            total_loss += loss.item() * x.size(0)
        sched.step()
        total_loss /= len(train_ds)

        probs, labels, _ = run_inference(model, val_loader, device)
        rows = sweep_metrics(probs, labels)
        rec = pick_threshold(rows, args.max_fpr)
        score = rec["recall"] if rec["met"] else rec["recall"] - 1.0
        history.append({"epoch": epoch, "train_loss": total_loss, "val_recall_at_maxfpr": rec["recall"],
                        "val_fpr": rec["fpr_on_normal"], "val_threshold": rec["threshold"], "met": rec["met"]})
        print(f"epoch {epoch}: loss={total_loss:.4f} val_recall@fpr<={args.max_fpr}={rec['recall']:.3f} "
              f"(fpr={rec['fpr_on_normal']:.3f}, thr={rec['threshold']}, met={rec['met']})")
        if score > best_score:
            best_score = score
            best_epoch = epoch
            torch.save(model.state_dict(), args.out / "best.pt")

    with (args.out / "train_history.json").open("w") as f:
        json.dump({"history": history, "best_epoch": best_epoch}, f, indent=2)

    print(f"\nLoading best checkpoint from epoch {best_epoch}")
    model.load_state_dict(torch.load(args.out / "best.pt"))

    probs, labels, names = run_inference(model, val_loader, device)
    write_eval_report(args.out / "eval_val", "val", probs, labels, names, 0.5, args.max_fpr)
    thr = json.loads((args.out / "eval_val" / "recommended_threshold.json").read_text())["threshold"]
    val_metrics = write_eval_report(args.out / "eval_val", "val", probs, labels, names, thr, args.max_fpr)
    write_provenance(args.out / "eval_val", args, "val", thr)
    print("val (at recommended threshold):", json.dumps(val_metrics, indent=2))

    probs, labels, names = run_inference(model, test_loader, device)
    test_metrics = write_eval_report(args.out / "eval_test", "test", probs, labels, names, thr, args.max_fpr)
    write_provenance(args.out / "eval_test", args, "test", thr)
    print("test (one-time exam):", json.dumps(test_metrics, indent=2))

    probs, labels, names = run_inference(model, ood_loader, device)
    ood_metrics = write_eval_report(args.out / "eval_ood", "ood", probs, labels, names, thr, args.max_fpr)
    write_provenance(args.out / "eval_ood", args, "ood", thr)
    print("ood (3 unseen locations):", json.dumps(ood_metrics, indent=2))


if __name__ == "__main__":
    main()
