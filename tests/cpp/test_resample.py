"""The tables of the C++ version, and the kernel for the GPU run on the CPU."""

from pathlib import Path

import numpy as np
import pytest

from motkit.detection.model import ModelSpec, read_model
from motkit.detection.preprocess import preprocess
from motkit.detection.resample import weight_table
from tests.cpp.tools import run_tool
from tests.resize_cases import SIZES, noise

MODELS = Path(__file__).parents[2] / "models"
MODEL = read_model(str(MODELS / "dfine_s.yaml"))
WIDE = read_model(str(MODELS / "dfine_s_1280x736.yaml"))


@pytest.mark.parametrize("size", sorted({side for size in SIZES for side in size}))
@pytest.mark.parametrize("new_size", [640, 384, 736, 1280])
def test_the_weights_are_those_of_python(size: int, new_size: int) -> None:
    expected = weight_table(size, new_size)

    table = np.frombuffer(run_tool("weights", size, new_size), dtype=np.int32)

    assert table[0] == expected.weights.shape[1]
    np.testing.assert_array_equal(table[1:][: 2 * new_size], expected.bounds.ravel())
    np.testing.assert_array_equal(table[1:][2 * new_size :], expected.weights.ravel())


def _assert_same_input(model: ModelSpec, *pictures: np.ndarray) -> None:
    """Compare the kernel with the way of the CPU, which calls Pillow.

    The pictures, of one size, are given to the kernel together; each of them has to
    come out as it does alone.
    """
    planes = run_tool(
        "resize_on_cpu",
        *pictures[0].shape[:2],
        model.height,
        model.width,
        int(model.channels == "rgb"),
        model.divide_by,
        len(pictures),
        data=b"".join(picture.tobytes() for picture in pictures),
    )

    expected = np.concatenate([preprocess(picture, model)[0] for picture in pictures])
    np.testing.assert_array_equal(
        np.frombuffer(planes, dtype=np.float32).reshape(expected.shape), expected
    )


@pytest.mark.parametrize("model", [MODEL, WIDE], ids=["640x640", "736x1280"])
@pytest.mark.parametrize("size", SIZES, ids=lambda size: f"{size[0]}x{size[1]}")
def test_the_kernel_makes_the_input_of_the_model(
    size: tuple[int, int], model: ModelSpec
) -> None:
    _assert_same_input(model, noise(*size))


@pytest.mark.parametrize("size", [(720, 1280), (1280, 720), (300, 1000)])
def test_the_input_need_not_be_a_square_or_rgb(size: tuple[int, int]) -> None:
    """Nor a whole number of blocks: 387 * 641 pixels."""
    model = MODEL._replace(height=387, width=641, channels="bgr", divide_by=57.375)

    _assert_same_input(model, noise(*size))


@pytest.mark.parametrize("count", [2, 3, 4, 8])
def test_every_picture_of_a_batch_is_made_as_alone(count: int) -> None:
    """387 * 641 pixels, so a block of the GPU has pixels of two pictures."""
    model = MODEL._replace(height=387, width=641)

    _assert_same_input(model, *(noise(360, 480, seed) for seed in range(count)))
