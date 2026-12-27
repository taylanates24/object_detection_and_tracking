"""TensorRT engines of the trained model must find the objects that the CPU finds.

    python -m pytest -m gpu -rs

The numbers of an engine are too far from those of the CPU to be compared one by
one, so nearly all of the detections have to be the same object: the same class and
an IoU of at least 0.5. The reference is the FP32 model in ONNX Runtime on the CPU.
Its detections on the pictures are recorded; those on the frames of the sequence are
computed here, as only its tracks are recorded, and tracks change with small
differences in score.

`SORT_GOLDEN_MODEL` names the model file and `SORT_GOLDEN_MODEL_FP16` its FP16
copy, made with `export.to_fp16`. Needs the packages of requirements-export.txt and
requirements-tensorrt.txt.
"""

import os
from pathlib import Path

import pytest

pytest.importorskip("tensorrt")
pytest.importorskip("onnxruntime")

from cuda.bindings import runtime as cuda  # noqa: E402

from detection.detector import ModelDetector  # noqa: E402
from detection.model import read_model  # noqa: E402
from detection.trt_engine import TrtEngine  # noqa: E402
from export import build_engine  # noqa: E402
from tests.golden.model import harness  # noqa: E402
from tests.golden.model.compare import Record, same_objects  # noqa: E402
from tests.golden.model.records import PICTURES_CSV, read_record  # noqa: E402

pytestmark = pytest.mark.gpu

LEAST = {"SORT_GOLDEN_MODEL": 0.995, "SORT_GOLDEN_MODEL_FP16": 0.98}


def _named(variable: str) -> str:
    path = os.environ.get(variable)
    if not path:
        pytest.skip(f"set {variable} to run this test")
    return path


@pytest.fixture(scope="module", autouse=True)
def _a_gpu() -> None:
    try:
        status, count = cuda.cudaGetDeviceCount()
    except RuntimeError as error:  # the CUDA runtime library is not there
        pytest.skip(f"no CUDA: {error}")
    if status != cuda.cudaError_t.cudaSuccess or not count:
        pytest.skip("no CUDA device")


@pytest.fixture(scope="module", params=list(LEAST))
def engine(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> tuple[ModelDetector, float]:
    """A detector with an engine of the model, and the part it must find."""
    path = _named(request.param)
    if request.param == harness.MODEL_VARIABLE:
        harness.check_model(path)
    built: Path = tmp_path_factory.mktemp("engine") / "model.engine"
    build_engine.build_engine(path, str(built))
    model = read_model(str(harness.MODEL_FILE))
    detector = ModelDetector(model, TrtEngine(str(built)), harness.SCORE_THR)
    built.unlink()  # loaded already
    return detector, LEAST[request.param]


@pytest.fixture(scope="module")
def cpu_frames() -> Record:
    path = _named(harness.MODEL_VARIABLE)
    return harness.record_frames(harness.load_detector(path))


def _check(what: str, expected: Record, actual: Record, least: float) -> None:
    matched, total = same_objects(expected, actual)
    print(f"{what}: {matched} of {total} detections matched")
    assert total
    assert matched >= least * total


def test_engine_finds_the_objects_of_the_pictures(
    engine: tuple[ModelDetector, float],
) -> None:
    detector, least = engine
    found = {
        name: harness.record_picture(detector, name) for name in harness.picture_names()
    }

    _check("pictures", read_record(PICTURES_CSV), found, least)


def test_engine_finds_the_objects_of_the_sequence(
    engine: tuple[ModelDetector, float], cpu_frames: Record
) -> None:
    detector, least = engine

    _check("sequence", cpu_frames, harness.record_frames(detector), least)
