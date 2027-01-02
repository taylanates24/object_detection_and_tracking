"""The numbers of the preparation of a model input on a GPU, computed on the CPU.

`motkit.detection.cuda_preprocess` must make the input that
`motkit.detection.preprocess` makes, bit by bit. For a model that was trained with
Pillow, that needs the bilinear resize of Pillow for 8 bit pictures, as in its
`src/libImaging/Resample.c` (version 13.0.0): two passes with integer weights of 22
bits, the result rounded to 8 bits between them. The weights are computed here, with
the double precision that Pillow uses, so the GPU only adds integers. Nothing here needs
CUDA.
"""

import math
from typing import NamedTuple

import numpy as np

from motkit.detection.model import ModelSpec

PRECISION_BITS = 22  # of a weight: 1.0 is 1 << PRECISION_BITS


class Weights(NamedTuple):
    """Which pixels of one side make a pixel of the new side, and how much each."""

    bounds: np.ndarray  # (new size, 2) int32: the first pixel read and how many
    weights: np.ndarray  # (new size, taps) int32; 0 past the number of pixels read


def weight_table(size: int, new_size: int) -> Weights:
    """Return the weights of the bilinear resize of one side of a picture.

    A pixel of the new side is the weighted mean of the pixels under a triangle
    around it. When the side is made smaller the triangle grows with the factor, so
    that no pixel is skipped.
    """
    scale = size / new_size
    support = max(scale, 1.0)  # half the width of the triangle, in old pixels
    inverse = 1.0 / support
    taps = math.ceil(support) * 2 + 1
    bounds = np.zeros((new_size, 2), dtype=np.int32)
    weights = np.zeros((new_size, taps), dtype=np.int32)
    for index in range(new_size):
        center = (index + 0.5) * scale
        first = max(int(center - support + 0.5), 0)
        count = min(int(center + support + 0.5), size) - first
        values = [
            max(1.0 - abs((offset + first - center + 0.5) * inverse), 0.0)
            for offset in range(count)
        ]
        total = 0.0
        for value in values:  # in this order: `sum` of floats rounds differently
            total += value
        bounds[index] = first, count
        weights[index, :count] = [
            int(0.5 + value / total * (1 << PRECISION_BITS)) for value in values
        ]
    return Weights(bounds, weights)


def vertical_first(height: int, width: int, new_height: int, new_width: int) -> bool:
    """Say whether Pillow resizes the columns before the rows.

    It does when the height shrinks by more than twice as many pixels as the width,
    as in a portrait video. The two orders round differently.
    """
    return height - new_height > 0 and height - new_height > (width - new_width) * 2


def value_table(divide_by: float) -> np.ndarray:
    """Return the input value of the model for every value of a pixel, 0 to 255.

    The same division as on the CPU: a multiplication by the inverse rounds many of
    the values differently.
    """
    return np.arange(256, dtype=np.float32) / np.float32(divide_by)


def runs_on_gpu(model: ModelSpec) -> bool:
    """Say whether the input of the model can be prepared on the GPU.

    Only the resize of Pillow to the whole input is written for the GPU.
    """
    return model.resampling == "pil" and model.resize == "stretch"


def check_image(image: np.ndarray) -> None:
    """Stop unless `image` is a picture as OpenCV reads it."""
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError(
            "An image is (height, width, 3) of uint8, not "
            f"{image.shape} of {image.dtype}."
        )
    if not image.size:
        raise ValueError(f"The image of shape {image.shape} has no pixel.")
