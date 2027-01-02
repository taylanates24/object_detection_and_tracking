"""`motkit/detection/trt_engine.py` and `export/build_engine.py`, on an NVIDIA GPU.

python -m pytest -m gpu -rs

Needs the packages of requirements-export.txt and requirements-tensorrt.txt. The
tests of the trained model also need its files, named by these variables:

    SORT_GPU_ONNX             YOLOX-x, the FP32 model
    SORT_GPU_ONNX_FP16        its FP16 copy
    SORT_GPU_DFINE_ONNX       D-FINE-S, made with export.adapt_dfine
    SORT_GPU_DFINE_ONNX_FP16  its FP16 copy
    SORT_GPU_IMAGES           a folder of pictures to run them on

The engines are compared with the FP32 model in ONNX Runtime on the CPU. The FP32
engine of YOLOX is held to it on every candidate with a score above 0.01. FP16 moves
some of these raw scores by more than the limits of FP32, so the FP16 engine is judged
by the detections that come out of it. D-FINE chooses among its queries inside the
model, so nearly equal scores can change places: both of its engines are judged by
detections too.
"""

import os
from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("tensorrt")
pytest.importorskip("onnxruntime")

from cuda.bindings import runtime as cuda  # noqa: E402
from onnx import TensorProto, helper, numpy_helper, save  # noqa: E402

from export import build_engine  # noqa: E402
from export.onnx_engine import OnnxEngine  # noqa: E402
from motkit.detection.model import ModelSpec, read_model  # noqa: E402
from motkit.detection.postprocess import Selection, postprocess  # noqa: E402
from motkit.detection.preprocess import preprocess  # noqa: E402
from motkit.detection.trt_engine import TrtEngine  # noqa: E402
from motkit.tracking.matching import match  # noqa: E402

pytestmark = pytest.mark.gpu

MODELS = Path(__file__).parents[1] / "models"
MODEL = read_model(str(MODELS / "yolox_x.yaml"))
DFINE = read_model(str(MODELS / "dfine_s.yaml"))
SHAPE = (1, 3, 2, 8)  # of the input of the small model: 48 numbers


@pytest.fixture(scope="module", autouse=True)
def _a_gpu() -> None:
    try:
        status, count = cuda.cudaGetDeviceCount()
    except RuntimeError as error:  # the CUDA runtime library is not there
        pytest.skip(f"no CUDA: {error}")
    if status != cuda.cudaError_t.cudaSuccess or not count:
        pytest.skip("no CUDA device")


def _small_model(path: Path, batch: int | str = 1, name: str = "images") -> str:
    """Write a model with 12 boxes, twice the input, and 4 scores, the input plus 1."""
    constants = {
        "two": np.array(2, np.float32),
        "one": np.array(1, np.float32),
        "rows": np.array([-1, 12, 4], np.int64),
    }
    graph = helper.make_graph(
        [
            helper.make_node("Mul", [name, "two"], ["doubled"]),
            helper.make_node("Reshape", ["doubled", "rows"], ["boxes"]),
            helper.make_node("Add", [name, "one"], ["raised"]),
            helper.make_node("Reshape", ["raised", "rows"], ["scores"]),
        ],
        "small",
        [helper.make_tensor_value_info(name, TensorProto.FLOAT, [batch, *SHAPE[1:]])],
        [
            helper.make_tensor_value_info(out, TensorProto.FLOAT, [batch, 12, 4])
            for out in ("boxes", "scores")
        ],
        [numpy_helper.from_array(value, key) for key, value in constants.items()],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
    model.ir_version = 10
    save(model, path)
    return str(path)


def _engine(onnx_path: str, folder: Path) -> TrtEngine:
    """Build an engine of the model, load it and remove the file."""
    path = folder / "model.engine"
    build_engine.build_engine(onnx_path, str(path))
    engine = TrtEngine(str(path))
    path.unlink()  # an engine of a real model is hundreds of megabytes
    return engine


def test_the_command_builds_an_engine_that_computes_the_model(tmp_path: Path) -> None:
    path = str(tmp_path / "small.engine")
    build_engine.main(
        ["--input", _small_model(tmp_path / "small.onnx"), "--output", path]
    )

    engine = TrtEngine(path)

    assert engine.input_shape == SHAPE
    assert engine.classes == 4
    images = np.random.default_rng(0).random(SHAPE, np.float32)
    boxes, scores = engine(images)
    engine(images + 1)  # the arrays of the call before must keep their values
    np.testing.assert_array_equal(boxes, (images * 2).reshape(1, 12, 4))
    np.testing.assert_array_equal(scores, (images + 1).reshape(1, 12, 4))


def test_an_engine_of_a_fixed_batch_computes_every_image(tmp_path: Path) -> None:
    engine = _engine(_small_model(tmp_path / "small.onnx", batch=2), tmp_path)

    assert engine.input_shape == (2, *SHAPE[1:])
    images = np.random.default_rng(0).random((2, *SHAPE[1:]), np.float32)
    boxes, scores = engine(images)
    np.testing.assert_array_equal(boxes, (images * 2).reshape(2, 12, 4))
    np.testing.assert_array_equal(scores, (images + 1).reshape(2, 12, 4))


def test_the_parts_of_a_call_give_what_the_call_gives(tmp_path: Path) -> None:
    engine = _engine(_small_model(tmp_path / "small.onnx"), tmp_path)
    images = np.random.default_rng(0).random(SHAPE, np.float32)
    boxes, scores = engine(images + 1)

    # an array that is not contiguous is copied before it goes to the GPU
    engine.send(np.asfortranarray(images + 1))
    for _ in range(3):  # the input stays on the GPU
        engine.submit()
        engine.wait()
    found = engine.read()
    engine.submit()
    engine.copy_out()
    engine.wait()
    fetched = engine.fetch()

    for outputs in (found, fetched):
        np.testing.assert_array_equal(outputs[0], boxes)
        np.testing.assert_array_equal(outputs[1], scores)
    with pytest.raises(ValueError, match="takes images of shape"):
        engine.send(np.zeros((1, 3, 8, 2), np.float32))


def test_images_of_another_shape_are_refused(tmp_path: Path) -> None:
    engine = _engine(_small_model(tmp_path / "small.onnx"), tmp_path)

    with pytest.raises(ValueError, match=r"takes images of shape \(1, 3, 2, 8\)"):
        engine(np.zeros((1, 3, 8, 2), np.float32))


def test_a_file_that_is_not_an_engine_is_refused(tmp_path: Path) -> None:
    (tmp_path / "model.engine").write_bytes(b"not an engine")

    with pytest.raises(SystemExit, match="cannot load this engine"):
        TrtEngine(str(tmp_path / "model.engine"))
    with pytest.raises(SystemExit, match="none.engine: No such file"):
        TrtEngine(str(tmp_path / "none.engine"))


@pytest.mark.parametrize(
    ("batch", "name", "message"),
    [("batch", "images", "must be fixed"), (1, "data", "must take images")],
)
def test_a_model_that_the_detector_cannot_run_is_not_built(
    tmp_path: Path, batch: int | str, name: str, message: str
) -> None:
    path = _small_model(tmp_path / "small.onnx", batch, name)

    with pytest.raises(SystemExit, match=message):
        build_engine.build_engine(path, str(tmp_path / "model.engine"))

    assert not (tmp_path / "model.engine").exists()


def _named(variable: str) -> str:
    value = os.environ.get(variable)
    if not value:
        pytest.skip(f"set {variable} to run this test")
    return value


def _inputs(model: ModelSpec) -> list[tuple]:
    """The model input and its scale of every picture of the folder."""
    frames = [
        cv2.imread(str(path))
        for path in sorted(Path(_named("SORT_GPU_IMAGES")).iterdir())
    ]
    assert frames and all(frame is not None for frame in frames)
    return [preprocess(frame, model) for frame in frames]


@pytest.fixture(scope="module")
def inputs() -> list[tuple]:
    return _inputs(MODEL)


@pytest.fixture(scope="module")
def reference(inputs: list[tuple]) -> list[tuple]:
    """The outputs of the FP32 model in ONNX Runtime."""
    engine = OnnxEngine(_named("SORT_GPU_ONNX"))
    return [engine(images) for images, _ in inputs]


def test_the_fp32_engine_computes_what_the_model_says(
    tmp_path: Path, inputs: list[tuple], reference: list[tuple]
) -> None:
    engine = _engine(_named("SORT_GPU_ONNX"), tmp_path)
    candidates, box_error, score_error = 0, 0.0, 0.0

    for (images, _), (boxes, scores) in zip(inputs, reference, strict=True):
        found_boxes, found_scores = engine(images)
        again = engine(images)
        np.testing.assert_array_equal(again[0], found_boxes)
        np.testing.assert_array_equal(again[1], found_scores)
        assert np.isfinite(found_boxes).all() and np.isfinite(found_scores).all()
        kept = scores[0].max(axis=1) > 0.01
        candidates += int(kept.sum())
        box_error = max(box_error, np.abs(found_boxes - boxes)[0][kept].max(initial=0))
        score_error = max(
            score_error, np.abs(found_scores - scores)[0][kept].max(initial=0)
        )

    print(f"FP32: {candidates} candidates, {box_error:.5f} px, {score_error:.6f}")
    assert candidates
    assert box_error <= 0.1
    assert score_error <= 0.001


def _same_objects(
    engine: TrtEngine,
    inputs: list[tuple],
    reference: list[tuple],
    model: ModelSpec,
    least_iou: float,
) -> tuple[int, int, float]:
    """Compare the detections above 0.4 of the engine with those of the model.

    Returns how many are the same object (their class, and an IoU of at least
    `least_iou`), how many there are on the side that has more, and the largest
    difference in score of a pair.
    """
    selection = Selection(0.4, model.nms_iou)
    total, matched, score_error = 0, 0, 0.0
    for (images, scale), raw in zip(inputs, reference, strict=True):
        found = engine(images)
        assert np.isfinite(found[0]).all() and np.isfinite(found[1]).all()
        expected, got = (
            postprocess(boxes[0], scores[0], scale, selection)
            for boxes, scores in (raw, found)
        )
        total += max(len(expected.labels), len(got.labels))
        for label in np.intersect1d(expected.labels, got.labels):
            mine, theirs = expected.labels == label, got.labels == label
            rows, columns = match(expected.boxes[mine], got.boxes[theirs], least_iou)
            matched += len(rows)
            apart = np.abs(expected.scores[mine][rows] - got.scores[theirs][columns])
            score_error = max(score_error, float(apart.max(initial=0)))
    return matched, total, score_error


def test_the_fp16_engine_finds_the_same_objects(
    tmp_path: Path, inputs: list[tuple], reference: list[tuple]
) -> None:
    engine = _engine(_named("SORT_GPU_ONNX_FP16"), tmp_path)

    matched, total, score_error = _same_objects(engine, inputs, reference, MODEL, 0.9)

    print(f"FP16: {matched} of {total} detections matched, {score_error:.5f} in score")
    assert total
    assert matched >= 0.99 * total
    assert score_error <= 0.01


@pytest.fixture(scope="module")
def dfine() -> tuple[list[tuple], list[tuple]]:
    """The inputs of D-FINE and the outputs of its FP32 model in ONNX Runtime."""
    model = OnnxEngine(_named("SORT_GPU_DFINE_ONNX"))
    inputs = _inputs(DFINE)
    return inputs, [model(images) for images, _ in inputs]


@pytest.mark.parametrize(
    ("variable", "least"),
    [("SORT_GPU_DFINE_ONNX", 0.995), ("SORT_GPU_DFINE_ONNX_FP16", 0.98)],
)
def test_the_dfine_engines_find_the_same_objects(
    tmp_path: Path, dfine: tuple, variable: str, least: float
) -> None:
    engine = _engine(_named(variable), tmp_path)

    matched, total, score_error = _same_objects(engine, *dfine, DFINE, 0.5)

    print(f"{variable}: {matched} of {total} matched, {score_error:.5f} in score")
    assert total
    assert matched >= least * total
