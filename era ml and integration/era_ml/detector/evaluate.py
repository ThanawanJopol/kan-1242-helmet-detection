"""Evaluate a trained ERA detector on one split. This is the built-in evaluation.

Example (validation first, then the frozen test split ONCE):
  python -m era_ml.detector.evaluate --model runs/helmet_v1/best --data ~/datasets/helmet_v1 \
      --split val --out runs/helmet_v1/eval_val
  python -m era_ml.detector.evaluate --model runs/helmet_v1/best --data ~/datasets/helmet_v1 \
      --split test --threshold-from runs/helmet_v1/eval_val/recommended_threshold.json \
      --out runs/helmet_v1/eval_test

Writes to --out:
  metrics.json               mAP50, mAP50-95, precision, recall per class, image-level rates
  per_class.csv              one row per class
  confusion_matrix.csv/.png  rows predicted, columns true, last = background
  threshold_sweep.csv        precision, recall and alarm rates for thresholds 0.05 to 0.95
                             in steps of 0.025 (fine enough that the picker below does not
                             jump straight past a usable threshold)
  recommended_threshold.json (val only) lowest threshold whose false-alarm rate on normal
                             images is <= --max-fpr; use it for the test run
  predictions.csv            raw boxes with score >= 0.01, with --dump
  provenance.json            model SHA-256, annotation SHA-256, git revision, device

The test split is a one-time exam. Choose the threshold on val, then run test once.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch

from era_ml.det_metrics import summarize, threshold_metrics
from era_ml.detector.common import CocoDetection, classes_of_model, load_model, make_collate, predict, read_classes
from era_ml.provenance import git_revision, sha256_file, write_json

SWEEP = tuple(round(0.05 + 0.025 * i, 4) for i in range(37))  # 0.05, 0.075, ..., 0.95


def plot_cm(cm: list[list[int]], names: list[str], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(names)), names, rotation=30)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("true"); ax.set_ylabel("predicted")
    for i, row in enumerate(cm):
        for j, v in enumerate(row):
            ax.text(j, i, str(v), ha="center", va="center", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def pick_threshold(sweep: list[dict], max_fpr: float) -> dict:
    """Lowest threshold whose image-level false-alarm rate on normal images <= max_fpr.
    `sweep` rows: {"threshold", "fpr_any", "recall_any"}. Falls back to the highest threshold."""
    ok = [r for r in sweep if r["fpr_any"] <= max_fpr]
    chosen = min(ok, key=lambda r: r["threshold"]) if ok else max(sweep, key=lambda r: r["threshold"])
    return {"threshold": chosen["threshold"], "max_fpr": max_fpr, "met": bool(ok),
            "fpr_any": chosen["fpr_any"], "recall_any": chosen["recall_any"], "chosen_on": "val"}


def write_reports(out: Path, ann: Path, preds: list[dict], thr: float, classes: list[str],
                  alert: list[str], split: str, max_fpr: float) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    result = summarize(ann, preds, thr, classes, alert)
    with (out / "per_class.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "gt_boxes", "precision", "recall", "map50", "map50_95", "threshold"])
        for c in classes:
            r = result["per_class"][c]
            w.writerow([c, r["gt_boxes"], f"{r['precision']:.4f}", f"{r['recall']:.4f}",
                        f"{r['map50']:.4f}", f"{r['map50_95']:.4f}", thr])
        w.writerow(["all", sum(result["per_class"][c]["gt_boxes"] for c in classes), "", "",
                    f"{result['map50']:.4f}", f"{result['map50_95']:.4f}", thr])
    with (out / "confusion_matrix.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["predicted\\true"] + classes + ["background"])
        for name, row in zip(classes + ["background"], result["confusion_matrix"]):
            w.writerow([name] + row)
    plot_cm(result["confusion_matrix"], classes + ["background"], out / "confusion_matrix.png")

    sweep_rows = []
    with (out / "threshold_sweep.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["threshold", "group", "precision", "recall", "image_tpr", "image_fpr_normal",
                    "precision_at_5pct_mix_ASSUMED"])
        for t in SWEEP:
            m = threshold_metrics(ann, preds, t, classes, alert)
            for c in alert + ["any_alert"]:
                il = m["image_level"][c]
                pc = m["per_class"].get(c, {})
                w.writerow([t, c, f"{pc.get('precision', float('nan')):.4f}", f"{pc.get('recall', float('nan')):.4f}",
                            f"{il['tpr']:.4f}", f"{il['fpr_on_normal']:.4f}",
                            "" if il["precision_at_mix"] is None else f"{il['precision_at_mix']:.4f}"])
            ia = m["image_level"]["any_alert"]
            sweep_rows.append({"threshold": t, "fpr_any": ia["fpr_on_normal"], "recall_any": ia["tpr"]})
    if split == "val":
        write_json(out / "recommended_threshold.json", pick_threshold(sweep_rows, max_fpr))
    write_json(out / "metrics.json", result)
    return result


def run_evaluation(model, processor, device, data: Path, split: str, thr: float, out: Path,
                   batch: int = 16, workers: int = 4, dump: bool = False, max_fpr: float = 0.01,
                   model_dir: str = "") -> dict:
    classes = classes_of_model(model)
    _, alert = read_classes(data)
    ann = data / "annotations" / f"{split}.json"
    ds = CocoDetection(ann, data / "images")
    loader = torch.utils.data.DataLoader(ds, batch_size=batch, num_workers=workers,
                                         collate_fn=make_collate(processor))
    preds = predict(model, processor, loader, device)
    result = write_reports(out, ann, preds, thr, classes, alert, split, max_fpr)
    result.update({"split": split, "images": len(ds), "model": model_dir})
    weights = Path(model_dir) / "model.safetensors" if model_dir else None
    write_json(out / "provenance.json", {
        "model": model_dir, "model_sha256": sha256_file(weights) if weights and weights.is_file() else "unknown",
        "annotations_sha256": sha256_file(ann), "git_revision": git_revision(), "split": split,
        "threshold": thr, "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"})
    if dump:
        names = {i["id"]: i["file_name"] for i in ds.images}
        with (out / "predictions.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_id", "file_name", "class", "score", "x0", "y0", "x1", "y1"])
            for p in preds:
                for b, sc, lab in zip(p["boxes"], p["scores"], p["labels"]):
                    w.writerow([p["image_id"], names[p["image_id"]], classes[int(lab)], f"{sc:.5f}"] +
                               [f"{v:.2f}" for v in b])
    write_json(out / "metrics.json", result)
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--threshold-from", type=Path, default=None,
                    help="recommended_threshold.json written by a val run; overrides --threshold")
    ap.add_argument("--max-fpr", type=float, default=0.01,
                    help="val only: highest image-level false-alarm rate on normal images you accept")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dump", action="store_true")
    args = ap.parse_args()

    thr = args.threshold
    if args.threshold_from:
        thr = float(json.loads(args.threshold_from.read_text())["threshold"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, processor = load_model(args.model)
    model.to(device)
    res = run_evaluation(model, processor, device, args.data, args.split, thr, args.out, args.batch,
                         args.workers, args.dump, args.max_fpr, args.model)
    print(json.dumps({k: res[k] for k in ("split", "images", "map50", "map50_95")}, indent=2))
    print(json.dumps(res["per_class"], indent=2))
    print(json.dumps(res["image_level"], indent=2))


if __name__ == "__main__":
    main()
