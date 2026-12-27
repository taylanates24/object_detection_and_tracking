"""`detection/cuda_detector.py` with a preprocessor, an engine and graphs that are not.

The kernel, a real engine and real graphs are tested on a GPU, in
tests/test_cuda_preprocess.py, tests/test_cuda_graph.py and
tests/golden/model/test_model_golden_trt.py.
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
# what is done for one picture: without a graph, at its capture, and from it
STEP_BY_STEP = ["prepare", "run", "read"]
CAPTURE = ["capture", "queue", "run", "copy out", "captured"]
FROM_GRAPH = ["stage", "launch", "wait"]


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

    def copy_out(self) -> None:
        self.log.append("copy out")

    def wait(self) -> None:
        self.log.append("wait")

    def read(self) -> tuple[np.ndarray, np.ndarray]:
        self.log.append("read")
        return self.fetch()

    def fetch(self) -> tuple[np.ndarray, np.ndarray]:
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
            return self._scale(image)

        def stage(self, image: np.ndarray) -> Scale:
            done.append("stage")
            return self._scale(image)

        def queue(self) -> None:
            done.append("queue")

        def _scale(self, image: np.ndarray) -> Scale:
            height, width = image.shape[:2]
            return Scale(64 / width, 32 / height)

    class Graph:
        """Runs the work once, so that `log` shows what a graph would hold."""

        def __init__(self, stream: int, work: Any, uses: tuple) -> None:
            assert stream == 7 and len(uses) == 2
            done.append("capture")
            work()
            done.append("captured")

        def launch(self) -> None:
            done.append("launch")

        def __del__(self) -> None:
            done.append("destroy")

    for name, contents in (
        ("cuda_preprocess", {"CudaPreprocessor": Preprocessor}),
        ("cuda_graph", {"CudaGraph": Graph}),
    ):
        stub = types.ModuleType(f"detection.{name}")
        vars(stub).update(contents)
        monkeypatch.setitem(sys.modules, f"detection.{name}", stub)
    return done


def test_the_input_goes_to_the_memory_and_the_stream_of_the_engine(log: list) -> None:
    detector = CudaDetector(MODEL, Engine(log), 0.4)

    found = detector.detect(np.zeros((64, 128, 3), np.uint8))

    assert log == [(MODEL, 7, 1234), *STEP_BY_STEP]
    assert found.boxes.tolist() == [[8, 16, 56, 80]]  # y1, x1, y2, x2
    assert found.scores.tolist() == pytest.approx([0.9])


def test_it_finds_what_the_detector_finds_with_the_same_outputs(log: list) -> None:
    image = np.zeros((64, 128, 3), np.uint8)
    expected = ModelDetector(MODEL, Engine(), 0.4).detect(image)

    found = CudaDetector(MODEL, Engine(), 0.4).detect(image)

    for one, other in zip(expected, found, strict=True):
        np.testing.assert_array_equal(one, other)


def _detect(detector: CudaDetector, log: list, height: int = 64) -> list:
    """Return what the detector does for one picture of 2 * height x height."""
    log.clear()
    found = detector.detect(np.zeros((height, 2 * height, 3), np.uint8))
    assert len(found.scores) == 1
    return list(log)


def test_the_work_is_captured_at_the_second_picture_of_a_size(log: list) -> None:
    detector = CudaDetector(MODEL, Engine(log), 0.4)

    first = _detect(detector, log)
    assert first == STEP_BY_STEP and not detector.on_graph

    assert _detect(detector, log) == CAPTURE + FROM_GRAPH and detector.on_graph
    assert _detect(detector, log) == FROM_GRAPH


def test_the_graph_is_destroyed_when_the_size_changes(log: list) -> None:
    detector = CudaDetector(MODEL, Engine(log), 0.4)
    _detect(detector, log)
    _detect(detector, log)

    changed = _detect(detector, log, height=128)

    # before the preprocessor makes the memory of the new size
    assert changed == ["destroy", *STEP_BY_STEP]
    assert not detector.on_graph
    assert _detect(detector, log, height=128) == CAPTURE + FROM_GRAPH


def test_pictures_of_alternating_sizes_are_never_captured(log: list) -> None:
    detector = CudaDetector(MODEL, Engine(log), 0.4)

    done = [_detect(detector, log, height) for height in (64, 128, 64, 128)]

    assert done == [STEP_BY_STEP] * 4


def test_without_graphs_every_picture_is_run_step_by_step(log: list) -> None:
    detector = CudaDetector(MODEL, Engine(log), 0.4, graph=False)

    done = [_detect(detector, log) for _ in range(3)]

    assert done == [STEP_BY_STEP] * 3 and not detector.on_graph


def test_a_capture_that_fails_is_said_once_and_the_work_goes_on(
    log: list, caplog: pytest.LogCaptureFixture
) -> None:
    class Refused:
        def __init__(self, *arguments: Any, **options: Any) -> None:
            raise RuntimeError("CUDA failed: cudaErrorStreamCaptureInvalidated")

    sys.modules["detection.cuda_graph"].CudaGraph = Refused  # type: ignore[attr-defined]
    detector = CudaDetector(MODEL, Engine(log), 0.4)

    done = [_detect(detector, log) for _ in range(4)]

    assert done == [STEP_BY_STEP] * 4 and not detector.on_graph
    (warning,) = caplog.records
    assert "cudaErrorStreamCaptureInvalidated" in warning.getMessage()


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
