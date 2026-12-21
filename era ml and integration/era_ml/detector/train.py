"""Fine-tune D-FINE on an ERA detection dataset (helmet today, any class list tomorrow).

Evaluation is built in: every --eval-every epochs the script scores the validation split
(mAP50, mAP50-95, per class) and keeps the best epoch. With --eval-test it also runs the full
evaluation on the frozen test split ONCE at the end, using the threshold chosen on val.

Example:
  nice -n 10 python -m era_ml.detector.train --data ~/datasets/helmet_v1 --out runs/helmet_v1 \
      --epochs 40 --batch 16 --workers 4 --eval-test

Writes to --out:
  results.csv               one row per epoch (loss, lr, val mAP50, mAP50-95, AP per class)
  train.log                 every line the run prints
  best/ last/               Hugging Face model folders (config + safetensors)
  best/selected_epoch.json  epoch of best/, its metrics and the model SHA-256
  train_args.json           arguments, git revision, annotation SHA-256
  eval_val/ eval_test/      full evaluation reports (see evaluate.py), with --eval-test

Epoch numbers are global: when --base-model is a folder this script wrote (it holds
trainer_state.json), the run continues the epoch count of that folder.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import torch

from era_ml.detector.common import (DEFAULT_BASE_MODEL, CocoDetection, load_model, make_collate, predict, read_classes,
                                    seed_everything, train_transforms)
from era_ml.detector.evaluate import run_evaluation
from era_ml.det_metrics import coco_ap
from era_ml.provenance import git_revision, sha256_file


def build_optimizer(model, lr: float, backbone_lr: float, wd: float):
    backbone, decay, no_decay = [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "backbone" in n:
            backbone.append(p)
        elif p.ndim == 1 or "norm" in n or "bias" in n:
            no_decay.append(p)
        else:
            decay.append(p)
    return torch.optim.AdamW([
        {"params": backbone, "lr": backbone_lr, "weight_decay": wd},
        {"params": decay, "lr": lr, "weight_decay": wd},
        {"params": no_decay, "lr": lr, "weight_decay": 0.0},
    ], lr=lr)


def lr_factor(step: int, total: int, warmup: int, flat_frac: float = 0.5) -> float:
    """Linear warmup, flat, then cosine decay to 5 percent."""
    if step < warmup:
        return (step + 1) / warmup
    flat_end = int(total * flat_frac)
    if step < flat_end:
        return 1.0
    t = (step - flat_end) / max(1, total - flat_end)
    return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * t))


def start_epoch_of(base_model: str) -> int:
    state = Path(base_model) / "trainer_state.json"
    if state.is_file():
        return int(json.loads(state.read_text()).get("global_epoch", 0))
    return 0


class Logger:
    def __init__(self, path: Path):
        self.path = path

    def __call__(self, msg: str) -> None:
        print(msg, flush=True)
        with self.path.open("a") as f:
            f.write(msg + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="dataset root: images/, annotations/, classes.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--backbone-lr", type=float, default=4e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--no-aug-epochs", type=int, default=3, help="last epochs without strong augmentation")
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--limit", type=int, default=None, help="debug: cap images per split")
    ap.add_argument("--eval-test", action="store_true", help="after training, run the test split ONCE")
    ap.add_argument("--max-fpr", type=float, default=0.01,
                    help="false-alarm rate on normal val images used to choose the alert threshold")
    ap.add_argument("--allow-cpu", action="store_true", help="debug only: train on CPU")
    args = ap.parse_args()

    if not torch.cuda.is_available() and not args.allow_cpu:
        sys.exit("CUDA GPU is required (use --allow-cpu only for a smoke test).")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(args.seed)
    classes, _alert = read_classes(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    log = Logger(args.out / "train.log")
    epoch0 = start_epoch_of(args.base_model)
    meta = {k: str(v) for k, v in vars(args).items()}
    meta.update({"classes": classes, "git_revision": git_revision(), "start_global_epoch": epoch0 + 1,
                 "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                 "torch": torch.__version__,
                 "annotations_sha256": {s: sha256_file(args.data / "annotations" / f"{s}.json")
                                        for s in ("train", "val", "test")
                                        if (args.data / "annotations" / f"{s}.json").is_file()}})
    (args.out / "train_args.json").write_text(json.dumps(meta, indent=2))
    log("[args] " + json.dumps(meta))

    model, processor = load_model(args.base_model, classes)
    model.to(device)
    collate = make_collate(processor)
    img_root = args.data / "images"
    train_ann, val_ann = args.data / "annotations" / "train.json", args.data / "annotations" / "val.json"
    train_ds = CocoDetection(train_ann, img_root, train_transforms(), args.limit)
    plain_train_ds = CocoDetection(train_ann, img_root, None, args.limit)
    val_ds = CocoDetection(val_ann, img_root, None, args.limit)
    pin = device.type == "cuda"
    mk = lambda ds, shuffle: torch.utils.data.DataLoader(  # noqa: E731
        ds, batch_size=args.batch, shuffle=shuffle, num_workers=args.workers, collate_fn=collate,
        pin_memory=pin, drop_last=shuffle and len(ds) >= args.batch, persistent_workers=args.workers > 0)
    train_loader, plain_loader, val_loader = mk(train_ds, True), mk(plain_train_ds, True), mk(val_ds, False)

    opt = build_optimizer(model, args.lr, args.backbone_lr, args.weight_decay)
    base_lrs = [g["lr"] for g in opt.param_groups]
    total = args.epochs * len(train_loader)
    log(f"[init] classes {classes} train {len(train_ds)} val {len(val_ds)} steps/epoch {len(train_loader)} "
        f"total {total} first global epoch {epoch0 + 1}")

    fields = ["epoch", "run_epoch", "train_loss", "lr", "seconds", "val_map50", "val_map50_95"] + \
        [f"{c}_{m}" for c in classes for m in ("map50", "map50_95")]
    res_path = args.out / "results.csv"
    with res_path.open("w", newline="") as f:
        csv.writer(f).writerow(fields)

    def save(folder: Path, global_epoch: int, global_step: int) -> None:
        model.save_pretrained(folder); processor.save_pretrained(folder)
        (folder / "trainer_state.json").write_text(json.dumps(
            {"global_epoch": global_epoch, "global_step": global_step, "base_model": args.base_model}, indent=2))

    best, step = -1.0, 0
    for run_epoch in range(1, args.epochs + 1):
        epoch = epoch0 + run_epoch
        model.train()
        loader = plain_loader if run_epoch > args.epochs - args.no_aug_epochs else train_loader
        t0, run_loss, n = time.time(), 0.0, 0
        for batch in loader:
            for g, b in zip(opt.param_groups, base_lrs):
                g["lr"] = b * lr_factor(step, total, args.warmup_steps)
            labels = [{k: v.to(device) for k, v in t.items()} for t in batch["labels"]]
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(pixel_values=batch["pixel_values"].to(device), labels=labels)
            loss = out.loss
            if not torch.isfinite(loss):
                log(f"[warn] non-finite loss at step {step}, batch skipped")
                opt.zero_grad(set_to_none=True)
                step += 1
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            opt.step()
            run_loss += loss.item(); n += 1; step += 1
            if step % 100 == 0:
                log(f"[train] epoch {epoch} step {step}/{total} loss {run_loss / n:.4f} "
                    f"lr {opt.param_groups[1]['lr']:.2e} {time.time() - t0:.0f}s")
        row = {"epoch": epoch, "run_epoch": run_epoch, "train_loss": run_loss / max(n, 1),
               "lr": opt.param_groups[1]["lr"], "seconds": time.time() - t0,
               "augmentation": loader is train_loader}
        save(args.out / "last", epoch, step)
        if run_epoch % args.eval_every == 0 or run_epoch == args.epochs:
            preds = predict(model, processor, val_loader, device)
            m = coco_ap(val_ann, preds, classes)
            row.update({"val_map50": m["map50"], "val_map50_95": m["map"]})
            for c in classes:
                row[f"{c}_map50"] = m["per_class"][c]["map50"]
                row[f"{c}_map50_95"] = m["per_class"][c]["map"]
            if m["map"] > best:
                best = m["map"]
                save(args.out / "best", epoch, step)
                sel = dict(row, selection="best val mAP50-95", base_model=args.base_model,
                           git_revision=meta["git_revision"],
                           model_sha256=sha256_file(args.out / "best" / "model.safetensors"))
                (args.out / "best" / "selected_epoch.json").write_text(json.dumps(sel, indent=2))
        log("[epoch] " + json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}))
        with res_path.open("a", newline="") as f:
            csv.writer(f).writerow([row.get(k, "") for k in fields])
    log(f"[done] best val mAP50-95 {best:.4f}")

    if best < 0:
        log("[warn] no validation epoch ran, skipping built-in evaluation")
        return
    best_dir = str(args.out / "best")
    bm, bp = load_model(best_dir)
    bm.to(device)
    log("[eval] full validation report")
    run_evaluation(bm, bp, device, args.data, "val", 0.5, args.out / "eval_val", args.batch, args.workers,
                   True, args.max_fpr, best_dir)
    if args.eval_test:
        thr = float(json.loads((args.out / "eval_val" / "recommended_threshold.json").read_text())["threshold"])
        log(f"[eval] test split, once, threshold {thr} chosen on val")
        res = run_evaluation(bm, bp, device, args.data, "test", thr, args.out / "eval_test", args.batch,
                             args.workers, True, args.max_fpr, best_dir)
        log("[eval] test " + json.dumps({k: res[k] for k in ("images", "map50", "map50_95")}))


if __name__ == "__main__":
    main()
