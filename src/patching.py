from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.functional import to_pil_image


def overlay_random_patch(
    batch: torch.Tensor,
    patch: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Overlay patch fully inside each image at a random location."""

    if batch.ndim != 4:
        raise ValueError(f"batch must have shape NCHW, got {tuple(batch.shape)}")
    if patch.ndim != 3:
        raise ValueError(f"patch must have shape CHW, got {tuple(patch.shape)}")
    n, c, h, w = batch.shape
    pc, ph, pw = patch.shape
    if c != pc:
        raise ValueError(f"channel mismatch: batch has {c}, patch has {pc}")
    if ph > h or pw > w:
        raise ValueError(f"patch {ph}x{pw} does not fit image {h}x{w}")

    out = batch.clone()
    max_y = h - ph
    max_x = w - pw
    for i in range(n):
        y = int(torch.randint(0, max_y + 1, (1,), generator=generator, device="cpu").item())
        x = int(torch.randint(0, max_x + 1, (1,), generator=generator, device="cpu").item())
        out[i, :, y : y + ph, x : x + pw] = patch.clamp(0.0, 1.0)
    return out


def save_patch_image(patch: torch.Tensor, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image = to_pil_image(patch.detach().cpu().clamp(0.0, 1.0))
    image.save(path)


def save_patched_examples(images: torch.Tensor, patch: torch.Tensor, out_dir: str | Path, *, limit: int = 12) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    patched = overlay_random_patch(images[:limit].detach().cpu(), patch.detach().cpu())
    for idx, tensor in enumerate(patched):
        to_pil_image(tensor.clamp(0.0, 1.0)).save(out_dir / f"patched_{idx:03d}.png")
