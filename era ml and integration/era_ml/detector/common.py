"""Shared parts of the ERA object-detector engine (helmet today, any class list tomorrow).

Model: D-FINE (Apache-2.0) through Hugging Face transformers (Apache-2.0). Start weights:
ustc-community/dfine-nano-coco (Apache-2.0, trained on COCO only), the same start as the
KAN-1008 weapon detector. The Objects365 checkpoints are NOT used, because the D-FINE README
says they can be subject to the Objects365 terms. Ultralytics (AGPL-3.0) is NOT used.

The class list lives in <data>/classes.json, written by the dataset builder:
  {"classes": ["helmet", "head_no_helmet"], "alert_classes": ["head_no_helmet"]}
A trained model folder keeps the same list in its config (id2label), so inference never
needs the file.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import torch
from PIL import Image
from torchvision import tv_tensors
from torchvision.transforms import v2 as T

DEFAULT_BASE_MODEL = "ustc-community/dfine-nano-coco"


def read_classes(data_root: Path) -> tuple[list[str], list[str]]:
    cfg = json.loads((Path(data_root) / "classes.json").read_text())
    classes = list(cfg["classes"])
    alert = list(cfg.get("alert_classes") or classes)
    unknown = [c for c in alert if c not in classes]
    if unknown:
        raise SystemExit(f"alert_classes not in classes: {unknown}")
    return classes, alert


def classes_of_model(model) -> list[str]:
    id2label = model.config.id2label
    return [id2label[i] for i in sorted(id2label, key=int)]


def load_model(path_or_id: str, classes: list[str] | None = None):
    """Load D-FINE. With `classes` the head is re-sized to them (training start).
    Without `classes` the model keeps the labels of its own folder (evaluation, inference)."""
    from transformers import AutoImageProcessor, DFineForObjectDetection

    kw = {}
    if classes is not None:
        kw = dict(num_labels=len(classes), id2label={i: c for i, c in enumerate(classes)},
                  label2id={c: i for i, c in enumerate(classes)}, ignore_mismatched_sizes=True)
    model = DFineForObjectDetection.from_pretrained(path_or_id, **kw)
    processor = AutoImageProcessor.from_pretrained(path_or_id)
    return model, processor


def train_transforms() -> T.Compose:
    """Augmentation for CCTV-like input: small objects, blur, compression, colour change."""
    return T.Compose([
        T.RandomPhotometricDistort(p=0.5),
        T.RandomZoomOut(fill=114, side_range=(1.0, 2.5), p=0.4),
        T.RandomIoUCrop(),
        T.RandomHorizontalFlip(),
        T.RandomApply([T.GaussianBlur(kernel_size=5, sigma=(0.1, 1.5))], p=0.2),
        T.RandomApply([T.JPEG(quality=(30, 90))], p=0.3),
        T.RandomGrayscale(p=0.05),
        T.SanitizeBoundingBoxes(min_size=2),
    ])


class CocoDetection(torch.utils.data.Dataset):
    """COCO-format split file plus an image root. Returns (info, image tensor, target)."""

    def __init__(self, ann_file: Path, image_root: Path, transforms=None, max_images: int | None = None):
        data = json.loads(Path(ann_file).read_text())
        self.image_root = Path(image_root)
        self.images = data["images"]
        if max_images:
            self.images = self.images[:max_images]
        self.anns: dict[int, list] = {}
        for a in data["annotations"]:
            self.anns.setdefault(a["image_id"], []).append(a)
        self.transforms = transforms

    def __len__(self) -> int:
        return len(self.images)

    def load(self, idx: int):
        info = self.images[idx]
        img = Image.open(self.image_root / info["file_name"]).convert("RGB")
        anns = self.anns.get(info["id"], [])
        boxes = [[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]]
                 for a in anns]
        labels = [a["category_id"] for a in anns]
        return info, img, boxes, labels

    def __getitem__(self, idx: int):
        info, img, boxes, labels = self.load(idx)
        img_t = T.functional.to_image(img)
        h, w = img_t.shape[-2:]
        bb = tv_tensors.BoundingBoxes(torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                                      format="XYXY", canvas_size=(h, w))
        target = {"boxes": bb, "labels": torch.tensor(labels, dtype=torch.int64)}
        if self.transforms is not None:
            img_t, target = self.transforms(img_t, target)
        return info, img_t, target


def to_processor_annotations(info: dict, target: dict) -> dict:
    anns = []
    for (x0, y0, x1, y1), lab in zip(target["boxes"].tolist(), target["labels"].tolist()):
        w, h = x1 - x0, y1 - y0
        anns.append({"bbox": [x0, y0, w, h], "category_id": int(lab), "area": w * h, "iscrowd": 0})
    return {"image_id": info["id"], "annotations": anns}


class _Collate:
    """Picklable stand-in for the old `collate` closure.

    DataLoader(num_workers>0) on Windows uses the spawn start method, which
    pickles the collate_fn to send it to worker processes. A nested closure
    can't be pickled there; a module-level class with __call__ can.
    """

    def __init__(self, processor):
        self.processor = processor

    def __call__(self, batch):
        infos, imgs, targets = zip(*batch)
        annotations = [to_processor_annotations(i, t) for i, t in zip(infos, targets)]
        enc = self.processor(images=list(imgs), annotations=annotations, return_tensors="pt")
        sizes = [tuple(img.shape[-2:]) for img in imgs]
        return {"pixel_values": enc["pixel_values"], "labels": enc["labels"],
                "infos": list(infos), "sizes": sizes}


def make_collate(processor):
    return _Collate(processor)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model, processor, loader, device, score_floor: float = 0.01) -> list[dict]:
    """Run the model on a loader. Return one dict per image, boxes in original pixels (xyxy)."""
    model.eval()
    out = []
    use_amp = device.type == "cuda"
    for batch in loader:
        pv = batch["pixel_values"].to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            outputs = model(pixel_values=pv)
        outputs.logits = outputs.logits.float()
        outputs.pred_boxes = outputs.pred_boxes.float()
        res = processor.post_process_object_detection(
            outputs, threshold=score_floor, target_sizes=torch.tensor(batch["sizes"], device=device))
        for info, r in zip(batch["infos"], res):
            out.append({"image_id": info["id"], "boxes": r["boxes"].cpu().numpy(),
                        "scores": r["scores"].cpu().numpy(), "labels": r["labels"].cpu().numpy()})
    return out
