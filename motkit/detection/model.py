"""Read and check the definition file of a detection model.

The file says what a model takes and what its outputs mean, so the detector does not
depend on which model it runs. The definition files are in `models/`.
"""

from typing import Any, NamedTuple

import numpy as np
import yaml

from motkit.config_checks import Rules, check_keys, check_mapping, check_values


def _is_name_list(value: list[Any]) -> bool:
    names = all(isinstance(name, str) and name for name in value)
    return bool(value) and names and len(set(value)) == len(value)


SIDE = ((int,), lambda x: x >= 1, "a whole number of pixels, 1 or more")
MODEL_RULES: Rules = {  # every key is needed
    "classes": ((list,), _is_name_list, "a list of different names"),
    "height": SIDE,
    "width": SIDE,
    "resize": ((str,), lambda x: x in ("letterbox", "stretch"), "letterbox or stretch"),
    "resampling": ((str,), lambda x: x in ("cv2", "pil"), "cv2 or pil"),
    "pad_value": (
        (int, type(None)),
        lambda x: x is None or 0 <= x <= 255,
        "a whole number from 0 to 255, or null",
    ),
    "channels": ((str,), lambda x: x in ("bgr", "rgb"), "bgr or rgb"),
    "divide_by": ((int, float), lambda x: 0 < x < np.inf, "a number above 0"),
    "nms_iou": (
        (int, float, type(None)),
        lambda x: x is None or 0 < x <= 1,
        "a number above 0, at most 1, or null",
    ),
}


class ModelSpec(NamedTuple):
    """What a definition file says."""

    classes: tuple[str, ...]  # the name of every label, in the order of the scores
    height: int  # of the model input, pixels
    width: int
    resize: str  # "letterbox": keep the shape and pad; "stretch": fill the input
    pad_value: int | None  # of a letterbox
    channels: str  # "bgr" or "rgb"
    divide_by: float  # pixel values from 0 to 255 are divided by this
    nms_iou: float | None  # None: the model gives no duplicate boxes
    resampling: str  # "cv2" or "pil": the library whose bilinear resize is used


def read_model(path: str) -> ModelSpec:
    """Read and check the definition file of a model."""
    with open(path) as file:
        values = check_mapping(yaml.safe_load(file), "the file", path)
    check_keys(values, tuple(MODEL_RULES), "", path)
    check_values(values, MODEL_RULES, "", path)
    if (values["pad_value"] is None) != (values["resize"] == "stretch"):
        raise SystemExit(
            f"{path}: pad_value must be a number with resize: letterbox and null "
            "with resize: stretch."
        )
    return ModelSpec(**{**values, "classes": tuple(values["classes"])})
