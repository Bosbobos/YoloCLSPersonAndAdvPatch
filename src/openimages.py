from __future__ import annotations

import csv
import gzip
import shutil
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image

from .image_ops import crop_person_or_center, save_jpeg

PERSON_LABEL = "/m/01g317"

DEFAULT_URLS = {
    "train_bbox": "https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv",
    "val_bbox": "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv",
    "test_bbox": "https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv",
    "train_labels": "https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-human-imagelabels.csv",
    "val_labels": "https://storage.googleapis.com/openimages/v5/validation-annotations-human-imagelabels.csv",
    "test_labels": "https://storage.googleapis.com/openimages/v5/test-annotations-human-imagelabels.csv",
    "train_images": "https://storage.googleapis.com/openimages/2018_04/train/train-images-boxable-with-rotation.csv",
    "val_images": "https://storage.googleapis.com/openimages/2018_04/validation/validation-images-with-rotation.csv",
    "test_images": "https://storage.googleapis.com/openimages/2018_04/test/test-images-with-rotation.csv",
}


class _NoopProgress:
    def __init__(self, iterable=None, **_kwargs):
        self.iterable = iterable

    def __iter__(self):
        return iter(()) if self.iterable is None else iter(self.iterable)

    def update(self, _n: int = 1) -> None:
        return None

    def set_postfix(self, **_kwargs) -> None:
        return None

    def close(self) -> None:
        return None


def _tqdm(iterable=None, **kwargs):
    try:
        from tqdm.auto import tqdm

        return tqdm(iterable, **kwargs)
    except Exception:
        return _NoopProgress(iterable, **kwargs)


def _chunks(items: list[str], size: int):
    size = max(1, int(size))
    for start in range(0, len(items), size):
        yield items[start : start + size]


@dataclass(frozen=True)
class SplitPlan:
    split: str
    person: int
    no_person: int


def download_file(url: str, path: str | Path, *, retries: int = 3, timeout: int = 60) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        return path
    tmp = path.with_suffix(path.suffix + ".tmp")
    for attempt in range(int(retries)):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response, tmp.open("wb") as f:
                shutil.copyfileobj(response, f)
            tmp.replace(path)
            return path
        except Exception:
            if attempt + 1 >= retries:
                raise
            time.sleep(2**attempt)
    return path


def ensure_metadata(metadata_dir: str | Path, urls: dict[str, str] | None = None) -> dict[str, Path]:
    urls = dict(DEFAULT_URLS if urls is None else urls)
    metadata_dir = Path(metadata_dir)
    paths = {}
    for key, url in _tqdm(urls.items(), desc="Open Images metadata", unit="file"):
        filename = url.rsplit("/", 1)[-1]
        paths[key] = download_file(url, metadata_dir / filename)
    return paths


def _open_text_csv(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", newline="")
    return path.open("r", newline="")


def load_image_url_map(path: str | Path) -> dict[str, str]:
    path = Path(path)
    urls: dict[str, str] = {}
    with _open_text_csv(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            image_id = row.get("ImageID")
            if not image_id:
                continue
            url = row.get("Thumbnail300KURL") or row.get("OriginalURL")
            if url:
                urls[image_id] = url
    return urls


def load_person_bboxes(path: str | Path, *, person_label: str = PERSON_LABEL) -> dict[str, tuple[float, float, float, float]]:
    path = Path(path)
    best: dict[str, tuple[float, float, float, float]] = {}
    best_area: dict[str, float] = {}
    with _open_text_csv(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("LabelName") != person_label:
                continue
            image_id = row["ImageID"]
            box = (
                float(row["XMin"]),
                float(row["YMin"]),
                float(row["XMax"]),
                float(row["YMax"]),
            )
            area = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
            if area > best_area.get(image_id, -1.0):
                best[image_id] = box
                best_area[image_id] = area
    return best


def load_verified_negative_ids(path: str | Path, *, person_label: str = PERSON_LABEL) -> list[str]:
    path = Path(path)
    ids = []
    with _open_text_csv(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("LabelName") == person_label and str(row.get("Confidence")) == "0":
                ids.append(row["ImageID"])
    return sorted(set(ids))


def _download_image(url: str, timeout: int = 30) -> Image.Image:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return Image.open(response).convert("RGB")


def _pixel_bbox(norm_bbox: tuple[float, float, float, float], image_size: tuple[int, int]) -> tuple[float, float, float, float]:
    w, h = image_size
    x1, y1, x2, y2 = norm_bbox
    return x1 * w, y1 * h, x2 * w, y2 * h


def build_person_cls_split(
    *,
    split: str,
    metadata_paths: dict[str, Path],
    output_root: str | Path,
    person_count: int,
    no_person_count: int,
    img_size: int = 224,
    margin: float = 0.15,
    retries: int = 2,
    download_batch_size: int = 128,
    download_workers: int = 16,
    candidate_oversample: float = 3.0,
) -> dict:
    """Download/crop one split into YOLO classification folder layout."""

    output_root = Path(output_root)
    image_urls = load_image_url_map(metadata_paths[f"{split}_images"])
    person_boxes = load_person_bboxes(metadata_paths[f"{split}_bbox"])
    negative_ids = load_verified_negative_ids(metadata_paths[f"{split}_labels"])
    negative_ids = [image_id for image_id in negative_ids if image_id not in person_boxes]

    summary = defaultdict(int)
    failure_examples: list[dict[str, str]] = []

    def record_failure(class_name: str, image_id: str, reason: str) -> None:
        summary[f"{class_name}_failed"] += 1
        if len(failure_examples) < 50:
            failure_examples.append({"split": split, "class": class_name, "image_id": image_id, "reason": reason})

    def process_one(class_name: str, image_id: str) -> tuple[str, str, str | None]:
        """Return status, image_id, reason."""

        url = image_urls.get(image_id)
        if not url:
            return "missing_url", image_id, "no image URL in image metadata"
        out_path = output_root / split / class_name / f"{image_id}.jpg"
        if out_path.exists():
            return "exists", image_id, None
        last_reason = "unknown error"
        for attempt in range(int(retries)):
            try:
                image = _download_image(url)
                bbox = None
                if class_name == "person":
                    bbox = _pixel_bbox(person_boxes[image_id], image.size)
                crop = crop_person_or_center(image, bbox=bbox, size=img_size, margin=margin)
                save_jpeg(crop, out_path)
                return "written", image_id, None
            except Exception as exc:  # noqa: BLE001 - bad remote images should not stop dataset creation.
                last_reason = f"{type(exc).__name__}: {exc}"
                if attempt + 1 < retries:
                    time.sleep(0.25 * (attempt + 1))
        return "failed", image_id, last_reason

    def write_examples(class_name: str, ids: Iterable[str], count: int) -> None:
        written = 0
        remaining_ids = list(ids)
        progress = _tqdm(total=count, desc=f"{split}/{class_name}", unit="img")
        workers = max(1, int(download_workers))
        cursor = 0
        batch_size = max(1, int(download_batch_size))
        max_candidates = min(len(remaining_ids), max(int(count), int(round(int(count) * max(1.0, float(candidate_oversample))))))
        while written < count and cursor < len(remaining_ids):
            if written >= count:
                break
            if cursor >= max_candidates:
                max_candidates = min(len(remaining_ids), max_candidates + max(batch_size, int(count)))
            take = min(len(remaining_ids) - cursor, batch_size)
            batch_ids = remaining_ids[cursor : cursor + take]
            cursor += take
            if workers == 1:
                results = [process_one(class_name, image_id) for image_id in batch_ids]
            else:
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    futures = [executor.submit(process_one, class_name, image_id) for image_id in batch_ids]
                    results = [future.result() for future in as_completed(futures)]
            for status, image_id, reason in results:
                if written >= count:
                    break
                if status in {"written", "exists"}:
                    written += 1
                    summary[f"{class_name}_{status}"] += 1
                    if hasattr(progress, "update"):
                        progress.update(1)
                elif status == "missing_url":
                    summary[f"{class_name}_missing_url"] += 1
                    if len(failure_examples) < 50:
                        failure_examples.append(
                            {
                                "split": split,
                                "class": class_name,
                                "image_id": image_id,
                                "reason": reason or "missing_url",
                            }
                        )
                else:
                    record_failure(class_name, image_id, reason or "failed")
                if hasattr(progress, "set_postfix"):
                    progress.set_postfix(
                        written=written,
                        checked=cursor,
                        failed=summary[f"{class_name}_failed"],
                        missing_url=summary[f"{class_name}_missing_url"],
                    )
        if hasattr(progress, "close"):
            progress.close()
        if written < count:
            raise RuntimeError(
                f"Could not build {split}/{class_name}: requested {count}, wrote {written}. "
                f"Candidates exhausted: {len(remaining_ids)}. "
                f"Failed={summary[f'{class_name}_failed']}, missing_url={summary[f'{class_name}_missing_url']}."
            )

    write_examples("person", sorted(person_boxes), int(person_count))
    write_examples("no_person", negative_ids, int(no_person_count))
    payload = dict(summary)
    payload["failure_examples"] = failure_examples
    return payload


def verify_dataset_images(root: str | Path, *, img_size: int = 224) -> dict:
    root = Path(root)
    counts = defaultdict(int)
    bad = []
    for split in ("train", "val", "test"):
        for cls in ("no_person", "person"):
            for path in sorted((root / split / cls).glob("*.jpg")):
                counts[f"{split}/{cls}"] += 1
                try:
                    with Image.open(path) as image:
                        if image.size != (img_size, img_size):
                            bad.append(str(path))
                except OSError:
                    bad.append(str(path))
    return {"counts": dict(counts), "bad_size_or_unreadable": bad[:50], "bad_total": len(bad)}
