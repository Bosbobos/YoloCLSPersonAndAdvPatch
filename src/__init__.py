"""Helpers for the autonomous person classification and patch notebooks."""

from .device import select_device
from .image_ops import crop_person_or_center
from .modeling import (
    binary_person_logit_from_output,
    binary_person_prob_from_output,
    convert_two_logit_checkpoint_to_one_logit,
    load_trained_cls_checkpoint,
    load_yolo_cls_model,
)
from .patching import overlay_random_patch
from .plots import LiveMetricPlot, make_live_plot

__all__ = [
    "LiveMetricPlot",
    "crop_person_or_center",
    "load_yolo_cls_model",
    "load_trained_cls_checkpoint",
    "binary_person_logit_from_output",
    "binary_person_prob_from_output",
    "convert_two_logit_checkpoint_to_one_logit",
    "make_live_plot",
    "overlay_random_patch",
    "select_device",
]
