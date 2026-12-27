"""`detection/cuda_detector.py` with a preprocessor and an engine that are not ones.

The kernel and a real engine are tested on a GPU, in tests/test_cuda_preprocess.py
and tests/golden/model/test_model_golden_trt.py.
"""

import sys
import types
from typing import Any

import numpy as np
import pytest

from detection.cuda_detector import CudaDetector
from detection.detector import ModelDetector
from detection.model import ModelSpec
from detection.preprocess import Scale

MODEL = ModelSpec(("car",), 32, 64, "stretch", None, "rgb", 255, None, "pil")


class Engine:
    """Finds one car; notes what is done to it in `log`."""

    input_shape = (1, 3, 32, 64)
    input_type = np.dtype(np.float32)
    stream = 7
    input_address = 1234

    def __init__(self, log: list | None = None) -> None:
        self.log = [] if log is None else log

    def __call__(self, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.submit()
        return self.read()

    def submit(self) -> None:
        self.log.append("run")

    def read(self) -> tuple[np.ndarray, np.ndarray]:
        self.log.append("read")
        boxes = np.array([[[8, 4, 40, 28]]], np.float32)
        return boxes, np.array([[[0.9]]], np.float32)


@pytest.fixture
def log(monkeypatch: pytest.MonkeyPatch) -> list:
    """Stand in for the preprocessor on the GPU, which halves a picture of 64x128."""
    done: list[Any] = []

    class Preprocessor:
        def __init__(self, *arguments: Any) -> None:
            done.append(arguments)

        def submit(self, image: np.ndarray) -> Scale:
            done.append("prepare")
            height, width = image.shape[:2]
            return Scale(64 / width, 32 / height)

    stub = types.ModuleType("detection.cuda_preprocess")
    stub.CudaPreprocessor = Preprocessor  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "detection.cuda_preprocess", stub)
    return done


def test_the_input_goes_to_the_memory_and_the_stream_of_the_engine(log: list) -> None:
    detector = CudaDetector(MODEL, Engine(log), 0.4)

    found = detector.detect(np.zeros((64, 128, 3), np.uint8))

    assert log == [(MODEL, 7, 1234), "prepare", "run", "read"]
    assert found.boxes.tolist() == [[8, 16, 56, 80]]  # y1, x1, y2, x2
    assert found.scores.tolist() == pytest.approx([0.9])


def test_it_finds_what_the_detector_finds_with_the_same_outputs(log: list) -> None:
    image = np.zeros((64, 128, 3), np.uint8)
    expected = ModelDetector(MODEL, Engine(), 0.4).detect(image)

    found = CudaDetector(MODEL, Engine(), 0.4).detect(image)

    for one, other in zip(expected, found, strict=True):
        np.testing.assert_array_equal(one, other)


@pytest.mark.parametrize(
    ("name", "value"),
    [("input_shape", (1, 3, 64, 32)), ("input_type", np.dtype(np.float16))],
)
def test_an_engine_that_cannot_take_the_input_is_refused(
    log: list, name: str, value: Any
) -> None:
    engine = Engine()
    setattr(engine, name, value)

    with pytest.raises(SystemExit, match="made on the GPU as float32"):
        CudaDetector(MODEL, engine, 0.4)

    assert log == []  # nothing is made on the GPU for it
