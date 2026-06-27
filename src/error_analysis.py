from __future__ import annotations

import csv
import shutil
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets

from .device import select_device
from .modeling import binary_person_prob_from_output
from .training import classification_transforms


CLASS_NAMES = {0: "no_person", 1: "person"}


@torch.no_grad()
def export_threshold_errors_from_loader(
    model: nn.Module,
    loader: DataLoader,
    split: str,
    output_dir: str | Path,
    *,
    threshold: float,
    device: str | torch.device | None = "auto",
    max_images_per_bucket: int | None = None,
) -> dict:
    """Export CSV plus copied FN/FP images for a threshold-based binary loader."""

    dev = select_device(device)
    model.eval()
    output_dir = Path(output_dir)
    split_out = output_dir / split
    split_out.mkdir(parents=True, exist_ok=True)

    ds = loader.dataset
    if not hasattr(ds, "samples"):
        raise RuntimeError("Expected loader.dataset.samples with (path, label) pairs")

    rows: list[dict] = []
    counts = {"false_negative": 0, "false_positive": 0, "true_positive": 0, "true_negative": 0}

    sample_index = 0
    for images, labels in loader:
        images = images.to(dev)
        probs = binary_person_prob_from_output(model(images)).detach().cpu()
        labels = labels.detach().cpu().long()
        preds = (probs >= float(threshold)).long()

        for label, pred, prob in zip(labels.tolist(), preds.tolist(), probs.tolist(), strict=True):
            source_path = Path(ds.samples[sample_index][0])
            if label == 1 and pred == 0:
                bucket = "false_negative"
            elif label == 0 and pred == 1:
                bucket = "false_positive"
            elif label == 1 and pred == 1:
                bucket = "true_positive"
            else:
                bucket = "true_negative"
            counts[bucket] += 1

            row = {
                "split": split,
                "path": str(source_path),
                "true_label": CLASS_NAMES[int(label)],
                "pred_label": CLASS_NAMES[int(pred)],
                "person_prob": float(prob),
                "threshold": float(threshold),
                "bucket": bucket,
            }
            rows.append(row)

            if bucket in {"false_negative", "false_positive"}:
                limit_ok = max_images_per_bucket is None or counts[bucket] <= int(max_images_per_bucket)
                if limit_ok:
                    destination = split_out / bucket / f"{counts[bucket]:04d}_p{prob:.3f}_{source_path.name}"
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source_path, destination)
            sample_index += 1

    csv_path = split_out / f"predictions_threshold_{threshold:.2f}.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["split", "path", "true_label", "pred_label", "person_prob", "threshold", "bucket"],
        )
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "split": split,
        "threshold": float(threshold),
        "total": len(rows),
        **counts,
        "csv_path": str(csv_path),
        "false_negative_dir": str(split_out / "false_negative"),
        "false_positive_dir": str(split_out / "false_positive"),
    }
    return summary


@torch.no_grad()
def export_threshold_errors(
    model: nn.Module,
    dataset_root: str | Path,
    split: str,
    output_dir: str | Path,
    *,
    threshold: float,
    img_size: int = 224,
    batch_size: int = 128,
    device: str | torch.device | None = "auto",
    num_workers: int = 0,
    max_images_per_bucket: int | None = None,
) -> dict:
    """Export CSV plus copied FN/FP images for a standard ImageFolder split."""

    dataset_root = Path(dataset_root)
    ds = datasets.ImageFolder(dataset_root / split, transform=classification_transforms(img_size, train=False))
    if ds.class_to_idx != {"no_person": 0, "person": 1}:
        raise RuntimeError(f"Expected class_to_idx {{'no_person': 0, 'person': 1}}, got {ds.class_to_idx}")
    loader = DataLoader(ds, batch_size=int(batch_size), shuffle=False, num_workers=int(num_workers))
    return export_threshold_errors_from_loader(
        model,
        loader,
        split,
        output_dir,
        threshold=threshold,
        device=device,
        max_images_per_bucket=max_images_per_bucket,
    )


def make_error_contact_sheet(
    image_dir: str | Path,
    output_path: str | Path,
    *,
    title: str,
    limit: int = 64,
    tile_size: int = 160,
    columns: int = 8,
) -> Path:
    image_dir = Path(image_dir)
    output_path = Path(output_path)
    paths = sorted(p for p in image_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})[:limit]
    if not paths:
        return output_path

    rows = (len(paths) + int(columns) - 1) // int(columns)
    title_h = 28
    label_h = 18
    sheet = Image.new("RGB", (int(columns) * tile_size, title_h + rows * (tile_size + label_h)), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    draw.text((8, 8), title, fill=(0, 0, 0), font=font)

    for idx, path in enumerate(paths):
        col = idx % int(columns)
        row = idx // int(columns)
        x = col * tile_size
        y = title_h + row * (tile_size + label_h)
        with Image.open(path) as image:
            image = image.convert("RGB").resize((tile_size, tile_size), Image.Resampling.LANCZOS)
        sheet.paste(image, (x, y))
        draw.text((x + 3, y + tile_size + 2), path.name[:24], fill=(0, 0, 0), font=font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)
    return output_path
