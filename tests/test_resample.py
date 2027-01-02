"""`motkit/detection/resample.py`: the numbers of the resize of the GPU, without one."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from motkit.detection.model import ModelSpec, read_model
from motkit.detection.preprocess import preprocess
from motkit.detection.resample import (
    PRECISION_BITS,
    check_image,
    runs_on_gpu,
    value_table,
    vertical_first,
    weight_table,
)
from tests.resize_cases import SIZES, noise

MODELS = Path(__file__).parents[1] / "models"


def _pass(pixels: np.ndarray, new_size: int, axis: int) -> np.ndarray:
    """Resize one side of the picture with the integer sums of the kernel."""
    bounds, weights = weight_table(pixels.shape[axis], new_size)
    moved = np.moveaxis(pixels, axis, 0).astype(np.int64)
    total = np.full((new_size, *moved.shape[1:]), 1 << (PRECISION_BITS - 1))
    for tap in range(weights.shape[1]):
        index = np.minimum(bounds[:, 0] + tap, len(moved) - 1)  # past it: weight 0
        total += moved[index] * weights[:, tap, None, None]
    assert total.max() < 2**31  # the kernel adds in int32
    resized = np.minimum(total >> PRECISION_BITS, 255).astype(np.uint8)
    return np.moveaxis(resized, 0, axis)


def _resized(picture: np.ndarray, height: int, width: int) -> np.ndarray:
    """What the kernel computes before the values: the two passes of Pillow."""
    passes = [(width, 1), (height, 0)]
    if vertical_first(*picture.shape[:2], height, width):
        passes.reverse()
    for new_size, axis in passes:
        picture = _pass(picture, new_size, axis)
    return picture


def _pillow(picture: np.ndarray, height: int, width: int) -> np.ndarray:
    resized = Image.fromarray(picture).resize(
        (width, height), Image.Resampling.BILINEAR
    )
    return np.asarray(resized)


@pytest.mark.parametrize("size", SIZES, ids=lambda size: f"{size[0]}x{size[1]}")
def test_the_weights_and_the_order_give_the_resize_of_pillow(
    size: tuple[int, int],
) -> None:
    picture = noise(*size)

    np.testing.assert_array_equal(
        _resized(picture, 640, 640), _pillow(picture, 640, 640)
    )


@pytest.mark.parametrize("new_size", [(384, 640), (736, 1280)])
@pytest.mark.parametrize("size", [(720, 1280), (1280, 720), (300, 1000), (1080, 1920)])
def test_the_new_size_need_not_be_a_square(
    size: tuple[int, int], new_size: tuple[int, int]
) -> None:
    """720p to 736 x 1280 keeps the width and makes the picture a little higher."""
    picture = noise(*size)

    np.testing.assert_array_equal(
        _resized(picture, *new_size), _pillow(picture, *new_size)
    )


@pytest.mark.parametrize("divide_by", [255, 1])
def test_the_table_gives_the_values_of_the_input_on_the_cpu(divide_by: float) -> None:
    every = np.arange(256, dtype=np.uint8).reshape(16, 16)
    picture = np.dstack([every] * 3)
    model = ModelSpec(("car",), 16, 16, "stretch", None, "bgr", divide_by, None, "pil")

    planes, _ = preprocess(picture, model)

    np.testing.assert_array_equal(planes[0, 0], value_table(divide_by)[every])
    assert value_table(divide_by).dtype == np.float32


@pytest.mark.parametrize(
    ("name", "expected"),
    [("dfine_s", True), ("dfine_s_1280x736", True), ("yolox_x", False)],
)
def test_only_a_resize_of_pillow_to_the_whole_input_runs_on_the_gpu(
    name: str, expected: bool
) -> None:
    assert runs_on_gpu(read_model(str(MODELS / f"{name}.yaml"))) is expected


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((4, 4), np.uint8),
        np.zeros((4, 4, 4), np.uint8),
        np.zeros((4, 4, 3), np.float32),
        np.zeros((0, 4, 3), np.uint8),
    ],
    ids=["grey", "four channels", "float", "empty"],
)
def test_what_is_not_a_picture_is_refused(image: np.ndarray) -> None:
    with pytest.raises(ValueError, match="image"):
        check_image(image)


def test_a_picture_is_accepted() -> None:
    check_image(np.zeros((4, 4, 3), np.uint8))
