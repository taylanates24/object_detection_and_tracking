"""CUDA graphs of the work of a frame, on an NVIDIA GPU.

    python -m pytest -m gpu -rs

The detectors run the small model of tests/test_trt_engine.py, whose boxes are twice
the input and whose scores are the input plus 1: every pixel of a picture is in the
outputs, so outputs of another picture show. Needs the packages of
requirements-export.txt and requirements-tensorrt.txt, but no trained model.
"""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("tensorrt")
pytest.importorskip("onnxruntime")

from cuda.bindings import runtime as cuda  # noqa: E402

from export import build_engine  # noqa: E402
from motkit.detection.cuda_detector import CudaDetector  # noqa: E402
from motkit.detection.cuda_graph import CudaGraph  # noqa: E402
from motkit.detection.cuda_status import checked  # noqa: E402
from motkit.detection.model import ModelSpec  # noqa: E402
from motkit.detection.preprocess import preprocess  # noqa: E402
from motkit.detection.trt_engine import TrtEngine  # noqa: E402
from tests.resize_cases import noise  # noqa: E402
from tests.test_trt_engine import _a_gpu, _small_model  # noqa: E402, F401

pytestmark = pytest.mark.gpu

# the input of the small model; its values are the pixels, as they are
MODEL = ModelSpec(("a",) * 4, 2, 8, "stretch", None, "bgr", 1, None, "pil")
SIZE, OTHER = (6, 24), (9, 40)  # height, width of pictures


@pytest.fixture(scope="module")
def engine_file(tmp_path_factory: pytest.TempPathFactory) -> str:
    folder: Path = tmp_path_factory.mktemp("graph")
    path = str(folder / "small.engine")
    build_engine.build_engine(_small_model(folder / "small.onnx"), path)
    return path


class Pair:
    """A detector with graphs and one without, each with an engine of its own."""

    def __init__(self, path: str) -> None:
        self.graph = CudaDetector(MODEL, TrtEngine(path), 0.4)
        self.stepped = CudaDetector(MODEL, TrtEngine(path), 0.4, graph=False)

    def check(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Fail unless both give the outputs of `image`; return those of the graph."""
        boxes, scores, scale = self.graph._run_model(image)
        expected, expected_scale = preprocess(image, MODEL)
        assert scale == expected_scale
        np.testing.assert_array_equal(boxes, (expected * 2).reshape(1, 12, 4))
        np.testing.assert_array_equal(scores, (expected + 1).reshape(1, 12, 4))
        for one, other in zip(
            (boxes, scores), self.stepped._run_model(image)[:2], strict=True
        ):
            np.testing.assert_array_equal(one, other)
        return boxes, scores


@pytest.fixture
def pair(engine_file: str) -> Iterator[Pair]:
    yield Pair(engine_file)


def test_every_picture_gets_its_own_outputs(pair: Pair) -> None:
    for seed in range(20):  # no two alike
        pair.check(noise(*SIZE, seed=seed))
        assert pair.graph.on_graph == (seed > 0)
    assert not pair.stepped.on_graph


def test_a_graph_is_captured_again_after_another_size(pair: Pair) -> None:
    sizes = [SIZE, SIZE, SIZE, OTHER, OTHER, OTHER, SIZE, SIZE, SIZE, OTHER]

    used = []
    for seed, size in enumerate(sizes):
        pair.check(noise(*size, seed=seed))
        used.append(pair.graph.on_graph)

    assert used == [False, True, True, False, True, True, False, True, True, False]


def test_the_outputs_of_a_picture_stay_when_the_next_one_is_run(pair: Pair) -> None:
    pair.check(noise(*SIZE, seed=0))
    boxes, scores = pair.check(noise(*SIZE, seed=1))
    assert pair.graph.on_graph
    kept = boxes.copy(), scores.copy()

    pair.check(noise(*SIZE, seed=2))

    np.testing.assert_array_equal(boxes, kept[0])
    np.testing.assert_array_equal(scores, kept[1])


@pytest.mark.parametrize("graph", [True, False])
def test_a_picture_keeps_its_outputs_when_the_next_one_is_started(
    pair: Pair, graph: bool
) -> None:
    detector = pair.graph if graph else pair.stepped
    sizes = [SIZE, SIZE, SIZE, OTHER, OTHER, SIZE, OTHER, SIZE, SIZE]
    pictures = [noise(*size, seed=seed) for seed, size in enumerate(sizes)]

    started = [detector.start(picture) for picture in pictures]  # none is asked for

    for picture, one in zip(pictures, started, strict=True):
        boxes, scores, scale = one.outputs()
        expected, expected_scale = preprocess(picture, MODEL)
        assert scale == expected_scale
        np.testing.assert_array_equal(boxes, (expected * 2).reshape(1, 12, 4))
        np.testing.assert_array_equal(scores, (expected + 1).reshape(1, 12, 4))


def test_after_a_capture_that_fails_the_engine_runs_without_graphs(
    pair: Pair, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    queue = pair.graph._queue
    stream = pair.graph._gpu_engine.stream

    def waits() -> None:
        queue()
        cuda.cudaStreamSynchronize(stream)  # not allowed in a capture

    monkeypatch.setattr(pair.graph, "_queue", waits)

    for seed in range(4):  # the same engine and stream
        pair.check(noise(*SIZE, seed=seed))
        assert not pair.graph.on_graph

    (warning,) = caplog.records
    assert "cannot be captured" in warning.getMessage()


def test_an_error_in_the_work_ends_the_capture(pair: Pair) -> None:
    stream = checked(cuda.cudaStreamCreate())

    def fails() -> None:
        raise ValueError("no work")

    with pytest.raises(ValueError, match="no work"):
        CudaGraph(int(stream), fails)

    assert checked(cuda.cudaStreamIsCapturing(stream)) == 0
    checked(cuda.cudaStreamDestroy(stream))
