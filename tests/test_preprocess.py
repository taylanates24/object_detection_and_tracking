"""`detection/preprocess.py`: from an image to the input of a model."""

import numpy as np
import pytest

from detection.model import ModelSpec
from detection.preprocess import preprocess

# 32 high, 64 wide: a swap of the two changes every result below
MODEL = ModelSpec(("car",), 32, 64, "letterbox", 114, "bgr", 1, None)


def _image(height: int, width: int) -> np.ndarray:
    return np.full((height, width, 3), 10, dtype=np.uint8)


def test_a_letterbox_keeps_the_shape_and_pads_the_bottom() -> None:
    images, scale = preprocess(_image(10, 40), MODEL)

    assert images.shape == (1, 3, 32, 64)
    assert images.dtype == np.float32
    assert images.flags.c_contiguous
    assert (images[..., :16, :] == 10).all()
    assert (images[..., 16:, :] == 114).all()
    assert scale == (1.6, 1.6)


def test_a_letterbox_pads_the_right_of_a_high_image() -> None:
    images, scale = preprocess(_image(40, 10), MODEL)

    assert (images[..., :, :8] == 10).all()
    assert (images[..., :, 8:] == 114).all()
    assert scale == (0.8, 0.8)


def test_the_scale_is_that_of_the_whole_pixels() -> None:
    model = MODEL._replace(height=640, width=640)

    images, scale = preprocess(_image(331, 517), model)

    # the width fills the input; the height, 409.75 pixels, is rounded to 410
    assert (images[0, 0, 409] == 10).all()
    assert (images[0, 0, 410] == 114).all()
    assert scale == pytest.approx((640 / 517, 410 / 331))


def test_stretch_fills_the_input_with_a_scale_for_each_side() -> None:
    model = MODEL._replace(resize="stretch", pad_value=None)

    images, scale = preprocess(_image(16, 16), model)

    assert images.shape == (1, 3, 32, 64)
    assert (images == 10).all()
    assert scale == (4, 2)


def test_the_channels_are_ordered_and_divided_as_the_model_takes_them() -> None:
    image = np.zeros((32, 64, 3), dtype=np.uint8)
    image[:] = (51, 102, 255)  # blue, green, red

    bgr, _ = preprocess(image, MODEL)
    rgb, _ = preprocess(image, MODEL._replace(channels="rgb", divide_by=255))

    assert bgr[0, :, 0, 0].tolist() == [51, 102, 255]
    assert rgb[0, :, 0, 0].tolist() == pytest.approx([1.0, 0.4, 0.2])


def test_a_very_thin_image_keeps_a_row() -> None:
    images, scale = preprocess(_image(1, 500), MODEL)

    assert images.shape == (1, 3, 32, 64)
    assert scale.y == 1
