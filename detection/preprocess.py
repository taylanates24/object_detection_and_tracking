"""Turn an image into the input of a model, as its definition file says."""

from typing import NamedTuple

import cv2
import numpy as np

from detection.model import ModelSpec


class Scale(NamedTuple):
    """By how much the width and the height of an image were changed."""

    x: float
    y: float


def _resized_size(height: int, width: int, model: ModelSpec) -> tuple[int, int]:
    """Return the height and the width of the image inside the model input."""
    if model.resize == "stretch":
        return model.height, model.width
    ratio = min(model.height / height, model.width / width)
    return max(1, int(height * ratio + 0.5)), max(1, int(width * ratio + 0.5))


def preprocess(image: np.ndarray, model: ModelSpec) -> tuple[np.ndarray, Scale]:
    """Make the input of the model from an image.

    A letterbox keeps the shape of the image, puts it in the top left corner and
    fills the rest at the right and the bottom, as YOLOX does.

    Args:
        image: (height, width, 3), blue first, as OpenCV reads it.
        model: The size, the order of the channels and the values the model takes.

    Returns:
        The input, (1, 3, model height, model width) float32, and the scale of the
        image in it. The sides are scaled by whole pixels, so the two scales differ
        a little.
    """
    height, width = image.shape[:2]
    new_height, new_width = _resized_size(height, width, model)
    resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    if model.channels == "rgb":
        resized = resized[..., ::-1]
    canvas = np.full(
        (model.height, model.width, 3), model.pad_value or 0, dtype=np.float32
    )
    canvas[:new_height, :new_width] = resized
    planes = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None])
    return planes / np.float32(model.divide_by), Scale(
        new_width / width, new_height / height
    )
