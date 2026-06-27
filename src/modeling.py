from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from .device import select_device


CLASS_NAMES = {0: "no_person", 1: "person"}


def _replace_classifier_head(model: nn.Module, num_classes: int) -> nn.Module:
    """Adapt common Ultralytics classification heads to a binary task."""

    head = getattr(model, "model", None)
    if isinstance(head, (list, nn.ModuleList, nn.Sequential)) and len(head) > 0:
        last = head[-1]
    else:
        last = model

    # Ultralytics Classify head usually exposes `.linear`.
    if hasattr(last, "linear") and isinstance(last.linear, nn.Linear):
        in_features = int(last.linear.in_features)
        last.linear = nn.Linear(in_features, int(num_classes))
        return model

    for module_name in ("fc", "classifier"):
        layer = getattr(last, module_name, None)
        if isinstance(layer, nn.Linear):
            setattr(last, module_name, nn.Linear(int(layer.in_features), int(num_classes)))
            return model
        if isinstance(layer, nn.Sequential):
            for idx in range(len(layer) - 1, -1, -1):
                if isinstance(layer[idx], nn.Linear):
                    layer[idx] = nn.Linear(int(layer[idx].in_features), int(num_classes))
                    return model

    linear_layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
    if len(linear_layers) == 1:
        old = linear_layers[0]
        raise RuntimeError(
            "Found a single Linear layer but cannot replace it safely without parent metadata. "
            f"Layer={old!r}"
        )
    raise RuntimeError("Could not locate a replaceable classification head in the YOLO model.")


def load_yolo_cls_model(
    weights: str | Path,
    *,
    num_classes: int = 2,
    device: str | torch.device | None = "auto",
    class_names: dict[int, str] | None = None,
) -> nn.Module:
    """Load an Ultralytics YOLO classification torch model and adapt it to num_classes."""

    from ultralytics import YOLO

    dev = select_device(device)
    yolo = YOLO(str(weights))
    model = yolo.model
    model = _replace_classifier_head(model, int(num_classes))
    model.names = dict(CLASS_NAMES if class_names is None else class_names)
    model.to(dev)
    return model


def logits_from_output(output: Any) -> torch.Tensor:
    """Normalize common YOLO classification outputs into an N x C tensor."""

    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)):
        # Ultralytics Classify returns (softmax_probs, raw_logits) in eval mode.
        for item in reversed(output):
            if isinstance(item, torch.Tensor) and item.ndim >= 2:
                return item
    if hasattr(output, "logits") and isinstance(output.logits, torch.Tensor):
        return output.logits
    raise TypeError(f"Unsupported model output type: {type(output)!r}")


def binary_person_logit_from_output(output: Any) -> torch.Tensor:
    """Return a single person logit. Positive means person, negative means no_person."""

    logits = logits_from_output(output)
    if logits.ndim == 1:
        return logits
    if logits.ndim != 2:
        raise ValueError(f"Expected logits with shape N or N x C, got {tuple(logits.shape)}")
    if logits.shape[1] == 1:
        return logits[:, 0]
    if logits.shape[1] == 2:
        return logits[:, 1] - logits[:, 0]
    raise ValueError(f"Expected binary logits with 1 or 2 columns, got {tuple(logits.shape)}")


def binary_person_prob_from_output(output: Any) -> torch.Tensor:
    return torch.sigmoid(binary_person_logit_from_output(output))


def save_training_checkpoint(
    model: nn.Module,
    path: str | Path,
    *,
    epoch: int,
    metrics: dict[str, float],
    config: dict[str, Any],
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "epoch": int(epoch),
            "metrics": dict(metrics),
            "config": dict(config),
            "class_names": CLASS_NAMES,
            "output_mode": "binary_one_logit",
        },
        path,
    )


def _infer_head_rows(state_dict: dict[str, torch.Tensor]) -> int:
    for key, value in state_dict.items():
        if key.endswith("linear.weight") and value.ndim == 2:
            return int(value.shape[0])
    raise RuntimeError("Could not infer classifier output size from checkpoint state_dict")


def load_trained_cls_checkpoint(
    checkpoint_path: str | Path,
    *,
    base_weights: str | Path = "yolo11s-cls.pt",
    device: str | torch.device | None = "auto",
) -> nn.Module:
    """Load a checkpoint saved by save_training_checkpoint into a YOLO cls model."""

    dev = select_device(device)
    checkpoint = torch.load(Path(checkpoint_path), map_location=dev)
    class_names = checkpoint.get("class_names", CLASS_NAMES)
    head_rows = _infer_head_rows(checkpoint["model_state_dict"])
    model = load_yolo_cls_model(base_weights, num_classes=head_rows, device=dev, class_names=class_names)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(dev)
    model.eval()
    return model


def convert_two_logit_checkpoint_to_one_logit(
    source_checkpoint: str | Path,
    target_checkpoint: str | Path,
    *,
    note: str = "Converted from two logits via person minus no_person.",
) -> Path:
    """Convert a 2-logit checkpoint to a 1-logit binary checkpoint preserving P(person)."""

    source_checkpoint = Path(source_checkpoint)
    target_checkpoint = Path(target_checkpoint)
    checkpoint = torch.load(source_checkpoint, map_location="cpu")
    state_dict = dict(checkpoint["model_state_dict"])

    linear_weight_key = None
    linear_bias_key = None
    for key, value in state_dict.items():
        if key.endswith("linear.weight") and value.ndim == 2 and value.shape[0] == 2:
            linear_weight_key = key
        if key.endswith("linear.bias") and value.ndim == 1 and value.shape[0] == 2:
            linear_bias_key = key
    if linear_weight_key is None or linear_bias_key is None:
        raise RuntimeError("Could not find a 2-row linear classification head to convert")

    weight = state_dict[linear_weight_key]
    bias = state_dict[linear_bias_key]
    state_dict[linear_weight_key] = (weight[1:2] - weight[0:1]).contiguous()
    state_dict[linear_bias_key] = (bias[1:2] - bias[0:1]).contiguous()

    checkpoint["model_state_dict"] = state_dict
    checkpoint["class_names"] = CLASS_NAMES
    checkpoint["output_mode"] = "binary_one_logit"
    checkpoint["conversion_note"] = note
    config = dict(checkpoint.get("config", {}))
    config["num_outputs"] = 1
    config["loss"] = "BCEWithLogitsLoss"
    checkpoint["config"] = config

    target_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, target_checkpoint)
    return target_checkpoint
