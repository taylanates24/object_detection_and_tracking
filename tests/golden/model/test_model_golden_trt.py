"""TensorRT engines of the trained model must find the objects that the CPU finds.

    python -m pytest -m gpu -rs

The numbers of an engine are too far from those of the CPU to be compared one by
one, so nearly all of the detections have to be the same object: the same class and
an IoU of at least 0.5. The reference is the FP32 model in ONNX Runtime on the CPU.
Its detections on the pictures are recorded; those on the frames of the sequence are
computed here, as only its tracks are recorded, and tracks change with small
differences in score.

The detector is the one that the program makes, which prepares the input of D-FINE on
the GPU and runs pictures of one size from a CUDA graph. Its detections and tracks
must be exactly those of the same engine with the input prepared on the CPU, of the
same detector without graphs, and of the program when it finishes each frame before
the next one is started.

`SORT_GOLDEN_MODEL` names the model file and `SORT_GOLDEN_MODEL_FP16` its FP16
copy, made with `export.to_fp16`. Needs the packages of requirements-export.txt and
requirements-tensorrt.txt.
"""

import os
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pytest

pytest.importorskip("tensorrt")
pytest.importorskip("onnxruntime")

from cuda.bindings import runtime as cuda  # noqa: E402

from export import build_engine  # noqa: E402
from motkit.config import DetectorConfig  # noqa: E402
from motkit.detection.cuda_detector import CudaDetector  # noqa: E402
from motkit.detection.detector import ModelDetector  # noqa: E402
from motkit.detection.model import read_model  # noqa: E402
from motkit.detection.trt_engine import TrtEngine  # noqa: E402
from motkit.program import (  # noqa: E402
    Detector,
    EarlyDetector,
    load_detector,
    look_ahead,
    process_frame,
    start_on_each,
)
from motkit.tracking import Tracker  # noqa: E402
from motkit.video import Frame  # noqa: E402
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


class Engines(NamedTuple):
    """One engine file of the model in two detectors."""

    program: Detector  # as the program makes it
    cpu: ModelDetector  # the input is made on the CPU
    stepped: CudaDetector  # the input is made on the GPU, without graphs
    least: float  # the part of the objects that it must find


@pytest.fixture(scope="module", params=list(LEAST))
def engine(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Engines:
    path = _named(request.param)
    if request.param == harness.MODEL_VARIABLE:
        harness.check_model(path)
    built: Path = tmp_path_factory.mktemp("engine") / "model.engine"
    build_engine.build_engine(path, str(built))
    section = DetectorConfig(str(harness.MODEL_FILE), str(built), harness.SCORE_THR)
    program = load_detector(section)
    model = read_model(str(harness.MODEL_FILE))
    cpu = ModelDetector(model, TrtEngine(str(built)), harness.SCORE_THR)
    stepped = CudaDetector(model, TrtEngine(str(built)), harness.SCORE_THR, graph=False)
    built.unlink()  # loaded already
    return Engines(program, cpu, stepped, LEAST[request.param])


@pytest.fixture(scope="module")
def cpu_frames() -> Record:
    path = _named(harness.MODEL_VARIABLE)
    return harness.record_frames(harness.load_detector(path))


def _check(what: str, expected: Record, actual: Record, least: float) -> None:
    matched, total = same_objects(expected, actual)
    print(f"{what}: {matched} of {total} detections matched")
    assert total
    assert matched >= least * total


def test_engine_finds_the_objects_of_the_pictures(engine: Engines) -> None:
    found = {
        name: harness.record_picture(engine.program, name)
        for name in harness.picture_names()
    }

    _check("pictures", read_record(PICTURES_CSV), found, engine.least)


def test_engine_finds_the_objects_of_the_sequence(
    engine: Engines, cpu_frames: Record
) -> None:
    found = harness.record_frames(engine.program)

    _check("sequence", cpu_frames, found, engine.least)


def _same(one: Record, other: Record) -> None:
    """Fail unless the two records are the same, number by number."""
    assert one.keys() == other.keys()
    for where in one:
        for expected, found in zip(one[where], other[where], strict=True):
            np.testing.assert_array_equal(expected, found, err_msg=where)


def test_the_input_of_the_gpu_gives_what_the_input_of_the_cpu_gives(
    engine: Engines,
) -> None:
    assert isinstance(engine.program, CudaDetector)

    for name in harness.picture_names():
        _same(
            {name: harness.record_picture(engine.cpu, name)},
            {name: harness.record_picture(engine.program, name)},
        )
    _same(harness.record_frames(engine.cpu), harness.record_frames(engine.program))
    assert engine.program.on_graph  # the frames are of one size
    _same(harness.record_sequence(engine.cpu), harness.record_sequence(engine.program))


def test_a_graph_gives_what_the_steps_give(engine: Engines) -> None:
    program = engine.program
    assert isinstance(program, CudaDetector)

    for name in harness.picture_names():
        program.detect(harness.read_picture(name)[::-1, ::-1].copy())  # its size
        found = harness.record_picture(program, name)  # so this one is from a graph

        assert program.on_graph
        _same({name: harness.record_picture(engine.stepped, name)}, {name: found})
    _same(harness.record_frames(engine.stepped), harness.record_frames(program))
    _same(harness.record_sequence(engine.stepped), harness.record_sequence(program))
    assert not engine.stepped.on_graph


def test_images_that_overlap_on_the_gpu_give_what_they_give_one_by_one(
    engine: Engines,
) -> None:
    program = engine.program
    assert isinstance(program, EarlyDetector)
    pictures = [harness.read_picture(name) for name in harness.picture_names()]
    images = [*pictures, *harness.frames(), *pictures[::-1]]
    expected = [program.detect(image) for image in images]
    one_by_one, overlapping = Tracker(), Tracker()

    frames = (Frame(n, n / harness.FPS, image) for n, image in enumerate(images))
    work = start_on_each(frames, program, lambda number: True)
    seen = 0
    for frame, finder in look_ahead(work):
        number, image = frame.number, frame.image
        assert finder is not None
        found = finder.detect(image)
        tracks = process_frame(image, finder, overlapping, 1 / harness.FPS)
        for one, other in zip(
            (*expected[number], *one_by_one.update(expected[number], 1 / harness.FPS)),
            (*found, *tracks),
            strict=True,
        ):
            np.testing.assert_array_equal(one, other, err_msg=f"image {number}")
        seen += 1
    assert seen == len(images)
