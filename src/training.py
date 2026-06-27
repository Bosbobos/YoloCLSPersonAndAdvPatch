from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Callable

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from .device import select_device
from .image_ops import list_image_paths
from .modeling import binary_person_logit_from_output, binary_person_prob_from_output, logits_from_output


def _tqdm(iterable, **kwargs):
    try:
        from tqdm.auto import tqdm

        return tqdm(iterable, **kwargs)
    except Exception:
        return iterable


def classification_transforms(img_size: int = 224, *, train: bool = False) -> transforms.Compose:
    ops: list[Callable] = [
        transforms.Resize((int(img_size), int(img_size))),
    ]
    if train:
        ops.extend(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.08, hue=0.02),
            ]
        )
    ops.append(transforms.ToTensor())
    return transforms.Compose(ops)


def _loader_kwargs(num_workers: int) -> dict:
    workers = max(0, int(num_workers))
    kwargs = {
        "num_workers": workers,
        "pin_memory": bool(torch.cuda.is_available()),
    }
    if workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return kwargs


def make_cls_loader(
    root: str | Path,
    split: str,
    *,
    img_size: int,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 2,
) -> DataLoader:
    ds = datasets.ImageFolder(Path(root) / split, transform=classification_transforms(img_size, train=shuffle))
    if ds.class_to_idx != {"no_person": 0, "person": 1}:
        raise RuntimeError(f"Expected class_to_idx {{'no_person': 0, 'person': 1}}, got {ds.class_to_idx}")
    return DataLoader(ds, batch_size=int(batch_size), shuffle=shuffle, **_loader_kwargs(num_workers))


def _select_paths(paths: list[Path], count: int, *, seed: int) -> list[Path]:
    if count >= len(paths):
        return list(paths)
    generator = torch.Generator().manual_seed(int(seed))
    order = torch.randperm(len(paths), generator=generator).tolist()
    return [paths[i] for i in order[: int(count)]]


class BinaryPathDataset(torch.utils.data.Dataset):
    def __init__(self, no_person_paths: list[Path], person_paths: list[Path], *, img_size: int, train: bool = False):
        self.samples = [(str(path), 0) for path in no_person_paths] + [(str(path), 1) for path in person_paths]
        self.class_to_idx = {"no_person": 0, "person": 1}
        self.tf = classification_transforms(img_size, train=train)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        from PIL import Image

        path, label = self.samples[idx]
        with Image.open(path) as image:
            tensor = self.tf(image.convert("RGB"))
        return tensor, torch.tensor(label, dtype=torch.long)


def make_balanced_cls_loader(
    root: str | Path,
    split: str,
    *,
    img_size: int,
    batch_size: int,
    shuffle: bool,
    seed: int = 17,
    num_workers: int = 2,
) -> DataLoader:
    split_root = Path(root) / split
    no_person_paths = list_image_paths(split_root / "no_person")
    person_paths = list_image_paths(split_root / "person")
    if not no_person_paths:
        raise RuntimeError(f"No no_person images found in {split_root / 'no_person'}")
    if not person_paths:
        raise RuntimeError(f"No person images found in {split_root / 'person'}")

    per_class = min(len(no_person_paths), len(person_paths))
    no_person_paths = _select_paths(no_person_paths, per_class, seed=seed)
    person_paths = _select_paths(person_paths, per_class, seed=seed + 1)
    ds = BinaryPathDataset(no_person_paths, person_paths, img_size=img_size, train=shuffle)
    return DataLoader(ds, batch_size=int(batch_size), shuffle=shuffle, **_loader_kwargs(num_workers))


def split_flat_person_paths(
    root: str | Path,
    *,
    val_fraction: float = 0.5,
    seed: int = 17,
) -> tuple[list[Path], list[Path]]:
    paths = list_image_paths(root)
    if not paths:
        raise RuntimeError(f"No images found in {root}")
    if len(paths) == 1:
        return paths, paths

    generator = torch.Generator().manual_seed(int(seed))
    order = torch.randperm(len(paths), generator=generator).tolist()
    shuffled = [paths[i] for i in order]
    n_val = int(round(len(shuffled) * float(val_fraction)))
    n_val = min(max(1, n_val), len(shuffled) - 1)
    return shuffled[:n_val], shuffled[n_val:]


def make_mixed_person_eval_loaders(
    classification_root: str | Path,
    flat_person_root: str | Path,
    *,
    img_size: int,
    batch_size: int,
    seed: int = 17,
    val_fraction: float = 0.5,
    num_workers: int = 2,
    balance_val: bool = True,
    balance_test: bool = True,
) -> tuple[DataLoader, DataLoader]:
    classification_root = Path(classification_root)
    no_person_val = list_image_paths(classification_root / "val" / "no_person")
    no_person_test = list_image_paths(classification_root / "test" / "no_person")
    if not no_person_val:
        raise RuntimeError(f"No no_person validation images found in {classification_root / 'val' / 'no_person'}")
    if not no_person_test:
        raise RuntimeError(f"No no_person test images found in {classification_root / 'test' / 'no_person'}")

    person_val, person_test = split_flat_person_paths(flat_person_root, val_fraction=val_fraction, seed=seed)
    if balance_val:
        per_class_val = min(len(no_person_val), len(person_val))
        no_person_val = _select_paths(no_person_val, per_class_val, seed=seed + 10)
        person_val = _select_paths(person_val, per_class_val, seed=seed + 11)
    if balance_test:
        per_class_test = min(len(no_person_test), len(person_test))
        no_person_test = _select_paths(no_person_test, per_class_test, seed=seed + 20)
        person_test = _select_paths(person_test, per_class_test, seed=seed + 21)

    val_ds = BinaryPathDataset(no_person_val, person_val, img_size=img_size, train=False)
    test_ds = BinaryPathDataset(no_person_test, person_test, img_size=img_size, train=False)
    val_loader = DataLoader(
        val_ds,
        batch_size=int(batch_size),
        shuffle=False,
        **_loader_kwargs(num_workers),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=int(batch_size),
        shuffle=False,
        **_loader_kwargs(num_workers),
    )
    return val_loader, test_loader


class FlatPersonDataset(torch.utils.data.Dataset):
    def __init__(self, items: list[Path], *, img_size: int):
        self.items = list(items)
        self.tf = classification_transforms(img_size, train=False)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        from PIL import Image

        path = self.items[idx]
        with Image.open(path) as image:
            tensor = self.tf(image.convert("RGB"))
        return tensor, torch.tensor(1, dtype=torch.long)


def make_flat_person_loader(
    root: str | Path,
    *,
    img_size: int,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 2,
) -> DataLoader:
    paths = list_image_paths(root)
    if not paths:
        raise RuntimeError(f"No images found in {root}")
    return DataLoader(
        FlatPersonDataset(paths, img_size=img_size),
        batch_size=int(batch_size),
        shuffle=shuffle,
        **_loader_kwargs(num_workers),
    )


def make_flat_person_loaders(
    root: str | Path,
    *,
    img_size: int,
    batch_size: int,
    val_fraction: float = 0.1,
    seed: int = 17,
    num_workers: int = 2,
) -> tuple[DataLoader, DataLoader]:
    paths = list_image_paths(root)
    if not paths:
        raise RuntimeError(f"No images found in {root}")
    generator = torch.Generator().manual_seed(int(seed))
    order = torch.randperm(len(paths), generator=generator).tolist()
    shuffled = [paths[i] for i in order]
    n_val = max(1, int(round(len(shuffled) * float(val_fraction)))) if len(shuffled) > 1 else 0
    val_paths = shuffled[:n_val]
    train_paths = shuffled[n_val:] if n_val else shuffled
    train_loader = DataLoader(
        FlatPersonDataset(train_paths, img_size=img_size),
        batch_size=int(batch_size),
        shuffle=True,
        **_loader_kwargs(num_workers),
    )
    val_loader = DataLoader(
        FlatPersonDataset(val_paths or train_paths, img_size=img_size),
        batch_size=int(batch_size),
        shuffle=False,
        **_loader_kwargs(num_workers),
    )
    return train_loader, val_loader


@torch.no_grad()
def evaluate_classifier(
    model: nn.Module,
    loader: DataLoader,
    *,
    device: str | torch.device | None = "auto",
    desc: str | None = None,
    person_threshold: float | None = None,
) -> dict:
    dev = select_device(device)
    model.eval()
    ce_criterion = nn.CrossEntropyLoss()
    bce_criterion = nn.BCEWithLogitsLoss()
    total_loss = 0.0
    total = 0
    correct = 0
    confusion = torch.zeros(2, 2, dtype=torch.long)
    iterator = _tqdm(loader, desc=desc, unit="batch", leave=False) if desc else loader
    for images, labels in iterator:
        images = images.to(dev)
        labels = labels.to(dev)
        output = model(images)
        logits = logits_from_output(output)
        if logits.ndim == 2 and logits.shape[1] == 2:
            loss = ce_criterion(logits, labels)
        else:
            binary_logits = binary_person_logit_from_output(output)
            loss = bce_criterion(binary_logits, labels.float())
        if person_threshold is None:
            if logits.ndim == 2 and logits.shape[1] == 2:
                preds = logits.argmax(dim=1)
            else:
                preds = (binary_person_logit_from_output(output) >= 0).long()
        else:
            person_probs = binary_person_prob_from_output(output)
            preds = (person_probs >= float(person_threshold)).long()
        total_loss += float(loss.item()) * int(labels.numel())
        total += int(labels.numel())
        correct += int((preds == labels).sum().item())
        for y, p in zip(labels.detach().cpu(), preds.detach().cpu(), strict=False):
            confusion[int(y), int(p)] += 1
    if total == 0:
        raise RuntimeError("Cannot evaluate on an empty loader")
    per_class = {}
    for cls_idx, cls_name in [(0, "no_person"), (1, "person")]:
        tp = int(confusion[cls_idx, cls_idx])
        fp = int(confusion[:, cls_idx].sum().item() - tp)
        fn = int(confusion[cls_idx, :].sum().item() - tp)
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        per_class[cls_name] = {"precision": precision, "recall": recall}
    return {
        "loss": total_loss / total,
        "accuracy": correct / total,
        "confusion": confusion.tolist(),
        "per_class": per_class,
    }

def append_metrics_csv(path: str | Path, row: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def write_json(path: str | Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
