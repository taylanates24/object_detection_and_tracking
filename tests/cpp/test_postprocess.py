"""The C++ detections of the outputs of a model are those of Python, bit by bit."""

import os
import subprocess

import numpy as np
import pytest

from motkit.detection.detector import Engine
from motkit.detection.model import read_model
from motkit.detection.postprocess import Selection, postprocess
from motkit.detection.preprocess import Scale, preprocess
from motkit.tracking import Detections
from tests.cpp.tools import run_tool, tool
from tests.golden.model import harness

SCALE = Scale(x=640 / 1920, y=640 / 1080)  # neither is a float32


def _detections(
    boxes: np.ndarray, scores: np.ndarray, scale: Scale, threshold: float
) -> Detections:
    data = boxes.astype(np.float32).tobytes() + scores.astype(np.float32).tobytes()
    written = run_tool("postprocess", *scores.shape, *scale, threshold, data=data)
    rows = [line.split() for line in written.decode().splitlines()]
    table = np.array(rows, dtype=float).reshape(-1, 6)
    return Detections(table[:, :4], table[:, 5], table[:, 4].astype(int))


def _assert_same(
    boxes: np.ndarray, scores: np.ndarray, scale: Scale = SCALE, threshold: float = 0.4
) -> Detections:
    boxes, scores = boxes.astype(np.float32), scores.astype(np.float32)
    expected = postprocess(boxes, scores, scale, Selection(threshold, None))
    found = _detections(boxes, scores, scale, threshold)
    for name in expected._fields:
        np.testing.assert_array_equal(
            getattr(found, name), getattr(expected, name), name
        )
    return found


@pytest.mark.parametrize("seed", range(10))
def test_random_outputs_give_the_same_bits(seed: int) -> None:
    """The size of the outputs of D-FINE, with about 100 detections."""
    rng = np.random.default_rng(seed)
    # Python numbers, as in the program: NumPy ones would make the division double
    width, height = rng.integers(300, 4000, 2).tolist()
    scale = Scale(640 / width, 640 / height)

    found = _assert_same(rng.random((300, 4)) * 640, rng.random((300, 10)) ** 20, scale)

    assert len(found.boxes) > 50


def test_equal_scores_keep_the_order_of_the_boxes() -> None:
    rng = np.random.default_rng(0)
    scores = rng.integers(0, 4, (300, 3)) / 4  # ties of boxes and of classes

    _assert_same(rng.random((300, 4)), scores)


@pytest.mark.parametrize("threshold", [0.0, 0.1, 0.4, 0.5, 1.0])
def test_a_score_at_the_threshold_is_no_detection(threshold: float) -> None:
    """The threshold is rounded to float32 first, as the scores are."""
    at = np.float32(threshold)
    scores = np.array([[np.nextafter(at, -1)], [at], [np.nextafter(at, 2)]])

    found = _assert_same(np.zeros((3, 4)), scores, threshold=threshold)

    assert len(found.scores) == 1


def test_a_score_that_is_not_a_number_is_passed_on() -> None:
    nan = np.nan
    scores = np.array([[0.1, nan], [nan, 0.9], [0.5, 0.2], [nan, nan], [0.2, 0.7]])

    found = _assert_same(np.arange(20).reshape(5, 4), scores)

    assert np.isnan(found.scores).sum() == 3


def test_no_box_and_no_detection() -> None:
    _assert_same(np.zeros((0, 4)), np.zeros((0, 10)))
    _assert_same(np.zeros((5, 4)), np.zeros((5, 10)))


def test_outputs_that_are_cut_off_are_refused() -> None:
    command = [tool("postprocess"), "2", "1", "1", "1", "0.4"]

    done = subprocess.run(command, input=b"\0" * 39, capture_output=True, timeout=60)

    assert done.returncode == 1
    assert b"ends too early" in done.stderr


@pytest.fixture(scope="module")
def engine() -> Engine:
    """Return the trained model of the golden files, run with ONNX Runtime."""
    path = os.environ.get(harness.MODEL_VARIABLE)
    if path is None:
        pytest.skip(f"{harness.MODEL_VARIABLE} does not name the model file")
    from export.onnx_engine import OnnxEngine  # needs ONNX Runtime

    harness.check_model(path)
    return OnnxEngine(path)


@pytest.mark.parametrize("name", harness.picture_names())
def test_outputs_of_the_trained_model_give_the_same_bits(
    engine: Engine, name: str
) -> None:
    model = read_model(str(harness.MODEL_FILE))
    images, scale = preprocess(harness.read_picture(name), model)
    boxes, scores = engine(images)

    found = _assert_same(boxes[0], scores[0], scale, harness.SCORE_THR)

    assert len(found.boxes) > 0
