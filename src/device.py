from __future__ import annotations

import torch


def select_device(device: str | torch.device | None = "auto") -> torch.device:
    """Return cuda, mps, or cpu in that order unless a concrete device is requested."""

    if isinstance(device, torch.device):
        return device
    if device is None or str(device).lower() == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(str(device))


def supports_autocast(device: torch.device) -> bool:
    return device.type == "cuda"

