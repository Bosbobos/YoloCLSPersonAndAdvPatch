from __future__ import annotations

from pathlib import Path
from typing import Iterable

from PIL import Image, ImageOps

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_image_paths(root: str | Path) -> list[Path]:
    root = Path(root).expanduser()
    if root.is_file() and root.suffix.lower() in IMAGE_SUFFIXES:
        return [root]
    if not root.exists():
        return []
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def center_square_box(width: int, height: int) -> tuple[int, int, int, int]:
    side = min(width, height)
    left = max(0, (width - side) // 2)
    top = max(0, (height - side) // 2)
    return left, top, left + side, top + side


def square_box_around_bbox(
    bbox_xyxy: Iterable[float],
    *,
    image_size: tuple[int, int],
    margin: float = 0.15,
) -> tuple[int, int, int, int]:
    width, height = image_size
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    box_w = max(1.0, x2 - x1)
    box_h = max(1.0, y2 - y1)
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    side = max(box_w, box_h) * (1.0 + float(margin) * 2.0)
    side = min(float(max(width, height)), max(1.0, side))
    left = cx - side / 2.0
    top = cy - side / 2.0
    right = left + side
    bottom = top + side

    if left < 0:
        right -= left
        left = 0.0
    if top < 0:
        bottom -= top
        top = 0.0
    if right > width:
        left -= right - width
        right = float(width)
    if bottom > height:
        top -= bottom - height
        bottom = float(height)

    left = max(0.0, left)
    top = max(0.0, top)
    right = min(float(width), right)
    bottom = min(float(height), bottom)
    side = min(right - left, bottom - top)
    if side <= 0:
        return center_square_box(width, height)
    return int(round(left)), int(round(top)), int(round(left + side)), int(round(top + side))


def crop_person_or_center(
    image: Image.Image,
    bbox: Iterable[float] | None = None,
    *,
    size: int = 224,
    margin: float = 0.15,
) -> Image.Image:
    """Crop a square around a person bbox or the image center, then resize to size x size."""

    image = ImageOps.exif_transpose(image).convert("RGB")
    if bbox is None:
        crop_box = center_square_box(*image.size)
    else:
        crop_box = square_box_around_bbox(bbox, image_size=image.size, margin=margin)
    return image.crop(crop_box).resize((int(size), int(size)), Image.Resampling.LANCZOS)


def save_jpeg(image: Image.Image, path: str | Path, *, quality: int = 95) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(path, format="JPEG", quality=int(quality), optimize=True)

