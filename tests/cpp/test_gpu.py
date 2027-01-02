"""The C++ version with TensorRT and CUDA, on an NVIDIA GPU, against Python.

    python -m pytest -m gpu -rs

The input of the model and its raw outputs have to be those of the Python version bit
by bit, from the same engine file. `SORT_CPP_GPU_TOOLS` names the directory of the
built programs. Needs the packages of requirements-export.txt and
requirements-tensorrt.txt; `SORT_GOLDEN_MODEL` names the trained model.
"""

import logging
import os
import subprocess
from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
import pytest
import yaml

pytest.importorskip("tensorrt")
pytest.importorskip("onnxruntime")

from onnx import TensorProto, helper, numpy_helper, save  # noqa: E402

from export import build_engine, set_batch  # noqa: E402
from motkit import program  # noqa: E402
from motkit.config import read_config  # noqa: E402
from motkit.detection.cuda_detector import CudaDetector  # noqa: E402
from motkit.detection.model import ModelSpec, read_model  # noqa: E402
from motkit.detection.postprocess import Selection, postprocess  # noqa: E402
from motkit.detection.preprocess import Scale, preprocess  # noqa: E402
from motkit.detection.trt_engine import TrtEngine  # noqa: E402
from tests.cpp.tools import gpu_tool  # noqa: E402
from tests.golden.model import harness  # noqa: E402
from tests.golden.model.compare import Boxes, same_objects  # noqa: E402
from tests.golden.model.records import PICTURES_CSV, read_record  # noqa: E402
from tests.golden.model.test_model_golden_trt import LEAST  # noqa: E402
from tests.resize_cases import SIZES, noise  # noqa: E402
from tests.test_trt_engine import _a_gpu  # noqa: E402, F401

pytestmark = pytest.mark.gpu


class Files(NamedTuple):
    """A definition file and an engine."""

    model: str
    engine: str


class Given(NamedTuple):
    """What the C++ program writes for one picture."""

    in_one_piece: bool
    images: np.ndarray | None  # the input of the model
    boxes: np.ndarray
    scores: np.ndarray


def _small_engine(folder: Path, model: ModelSpec, batch: int = 1) -> Files:
    """Build an engine whose boxes are its input and whose scores are the input + 1."""
    values = 3 * model.height * model.width
    rows = {"boxes": 4, "scores": len(model.classes)}
    constants = {"one": np.array(1, np.float32)} | {
        f"shape of {name}": np.array([batch, -1, side], np.int64)
        for name, side in rows.items()
    }
    shape = [batch, 3, model.height, model.width]
    graph = helper.make_graph(
        [
            helper.make_node("Reshape", ["images", "shape of boxes"], ["boxes"]),
            helper.make_node("Add", ["images", "one"], ["raised"]),
            helper.make_node("Reshape", ["raised", "shape of scores"], ["scores"]),
        ],
        "small",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, shape)],
        [
            helper.make_tensor_value_info(
                name, TensorProto.FLOAT, [batch, values // side, side]
            )
            for name, side in rows.items()
        ],
        [numpy_helper.from_array(value, key) for key, value in constants.items()],
    )
    onnx = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
    onnx.ir_version = 10
    save(onnx, folder / "small.onnx")
    engine, definition = folder / "small.engine", folder / "small.yaml"
    build_engine.build_engine(str(folder / "small.onnx"), str(engine))
    content = {**model._asdict(), "classes": list(model.classes)}
    definition.write_text(yaml.safe_dump(content))
    return Files(str(definition), str(engine))


def _run(
    files: Files,
    pictures: list[np.ndarray],
    one_piece: bool = True,
    ahead: bool = False,
) -> list[Given]:
    """Return what the C++ program gives for the pictures."""
    arguments = [*files, str(int(one_piece)), str(int(ahead)), str(len(pictures))]
    data = b"".join(
        np.array(picture.shape[:2], np.int32).tobytes() + picture.tobytes()
        for picture in pictures
    )
    done = subprocess.run(
        [gpu_tool("run_model"), *arguments],
        input=data,
        capture_output=True,
        timeout=300,
    )
    assert done.returncode == 0, done.stderr.decode()
    engine = TrtEngine(files.engine)
    boxes, scores = engine(np.zeros(engine.input_shape, np.float32))
    # of one picture, which the program writes for each one of a batch
    shapes = [(1, *boxes.shape[1:]), (1, *scores.shape[1:])]
    if not ahead:
        shapes.insert(0, (1, *engine.input_shape[1:]))
    counts = [int(np.prod(shape)) for shape in shapes]
    table = np.frombuffer(done.stdout, np.float32).reshape(len(pictures), -1)
    assert table.shape[1] == 1 + sum(counts)
    given = []
    for row in table:
        parts = np.split(row[1:], np.cumsum(counts)[:-1])
        arrays = [part.reshape(s) for part, s in zip(parts, shapes, strict=True)]
        flag = bool(row[:1].view(np.int32)[0])
        given.append(Given(flag, None if ahead else arrays[0], *arrays[-2:]))
    return given


def _check(
    files: Files, pictures: list[np.ndarray], given: Iterable[Given], one_piece: bool
) -> None:
    """Fail unless the outputs are those of the Python detector."""
    model = read_model(files.model)
    python = CudaDetector(model, TrtEngine(files.engine), 0.4, graph=one_piece)
    for number, (picture, one) in enumerate(zip(pictures, given, strict=True)):
        boxes, scores, _ = python._run_model(picture)
        np.testing.assert_array_equal(one.boxes, boxes, err_msg=f"picture {number}")
        np.testing.assert_array_equal(one.scores, scores, err_msg=f"picture {number}")
        assert one.in_one_piece == python.on_graph
        if one.images is not None:
            np.testing.assert_array_equal(one.images, preprocess(picture, model)[0])


DFINE = read_model(str(harness.MODEL_FILE))
# not a square, the other order of the channels and other values
OTHER = DFINE._replace(
    height=384, width=640, channels="bgr", divide_by=1, classes=("a", "b", "c", "d")
)


@pytest.fixture(scope="module")
def small(tmp_path_factory: pytest.TempPathFactory) -> Files:
    return _small_engine(tmp_path_factory.mktemp("small"), OTHER)


@pytest.mark.parametrize("one_piece", [True, False])
def test_the_input_is_that_of_the_cpu_for_every_size(
    small: Files, one_piece: bool
) -> None:
    pictures = [noise(*size, seed=seed) for size in SIZES for seed in range(2)]

    given = _run(small, pictures, one_piece)

    _check(small, pictures, given, one_piece)
    assert [one.in_one_piece for one in given] == [False, one_piece] * len(SIZES)


@pytest.mark.parametrize("one_piece", [True, False])
def test_pictures_that_overlap_on_the_gpu_keep_their_outputs(
    small: Files, one_piece: bool
) -> None:
    sizes = [(90, 160)] * 4 + [(160, 90)] * 3 + [(90, 160)] * 2 + [(1, 1)]
    pictures = [noise(*size, seed=seed) for seed, size in enumerate(sizes)]

    given = _run(small, pictures, one_piece, ahead=True)

    _check(small, pictures, given, one_piece)


@pytest.fixture(scope="module", params=["SORT_GOLDEN_MODEL", "SORT_GOLDEN_MODEL_FP16"])
def trained(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Files:
    path = os.environ.get(request.param)
    if not path:
        pytest.skip(f"set {request.param} to run this test")
    engine = str(tmp_path_factory.mktemp("trained") / "model.engine")
    build_engine.build_engine(path, engine)
    return Files(str(harness.MODEL_FILE), engine)


@pytest.mark.parametrize("ahead", [False, True])
@pytest.mark.parametrize("one_piece", [True, False])
def test_the_trained_model_gives_what_it_gives_in_python(
    trained: Files, one_piece: bool, ahead: bool
) -> None:
    pictures = [harness.read_picture(name) for name in harness.picture_names()]
    pictures += list(harness.frames())

    given = _run(trained, pictures, one_piece, ahead)

    _check(trained, pictures, given, one_piece)


def _flags(pictures: list[np.ndarray], batch: int, one_piece: bool) -> list[bool]:
    """Whether each picture is in a run from a graph: the second run of a size on."""
    flags: list[bool] = []
    before, at = None, 0
    while at < len(pictures):
        size = pictures[at].shape
        count = 1
        while count < batch and at + count < len(pictures):
            if pictures[at + count].shape != size:
                break
            count += 1
        flags += [one_piece and size == before] * count
        before, at = size, at + count
    return flags


@pytest.fixture(scope="module", params=[2, 4])
def small_batch(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> tuple[Files, int]:
    folder = tmp_path_factory.mktemp("small_batch")
    return _small_engine(folder, OTHER, request.param), request.param


@pytest.mark.parametrize("one_piece", [True, False])
@pytest.mark.parametrize("ahead", [True, False])
def test_every_picture_of_a_batch_comes_out_as_alone(
    small: Files, small_batch: tuple[Files, int], one_piece: bool, ahead: bool
) -> None:
    """Runs that are full and that are not, of sizes that change."""
    files, batch = small_batch
    sizes = [(90, 160)] * (2 * batch + 1) + [(160, 90)] * batch + [(90, 160)] * 3
    pictures = [noise(*size, seed=seed) for seed, size in enumerate(sizes)]
    model = read_model(small.model)
    alone = CudaDetector(model, TrtEngine(small.engine), 0.4, graph=False)

    given = _run(files, pictures, one_piece, ahead)

    for number, (picture, one) in enumerate(zip(pictures, given, strict=True)):
        boxes, scores, _ = alone._run_model(picture)
        np.testing.assert_array_equal(one.boxes, boxes, err_msg=f"picture {number}")
        np.testing.assert_array_equal(one.scores, scores, err_msg=f"picture {number}")
        if one.images is not None:
            np.testing.assert_array_equal(one.images, preprocess(picture, model)[0])
    assert [one.in_one_piece for one in given] == _flags(pictures, batch, one_piece)


BATCH = 4  # of the engines of the trained model


@pytest.fixture(scope="module", params=list(LEAST))
def trained_batch(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> tuple[Files, float]:
    """An engine of the trained model for `BATCH` pictures, and what it must find."""
    path = os.environ.get(request.param)
    if not path:
        pytest.skip(f"set {request.param} to run this test")
    folder = tmp_path_factory.mktemp("trained_batch")
    changed = str(folder / "batch.onnx")
    set_batch.main(["--input", path, "--output", changed, "--batch", str(BATCH)])
    engine = str(folder / "model.engine")
    build_engine.build_engine(changed, engine)
    return Files(str(harness.MODEL_FILE), engine), LEAST[request.param]


def _found(picture: np.ndarray, one: Given) -> Boxes:
    """The detections in a picture, from what the model gave for it."""
    height, width = picture.shape[:2]
    scale = Scale(DFINE.width / width, DFINE.height / height)
    found = postprocess(
        one.boxes[0], one.scores[0], scale, Selection(0.4, DFINE.nms_iou)
    )
    ids = np.zeros(len(found.labels), dtype=int)
    return Boxes(ids, found.labels, found.scores, found.boxes)


def test_every_place_of_a_batch_finds_the_objects_of_the_pictures(
    trained_batch: tuple[Files, float],
) -> None:
    files, least = trained_batch
    names = harness.picture_names()
    pictures = [harness.read_picture(name) for name in names for _ in range(BATCH)]

    given = _run(files, pictures, ahead=True)

    for place in range(BATCH):
        found = {
            name: _found(pictures[at], given[at])
            for at, name in zip(range(place, len(pictures), BATCH), names, strict=True)
        }
        matched, total = same_objects(read_record(PICTURES_CSV), found)
        print(f"place {place}: {matched} of {total} detections matched")
        assert total
        assert matched >= least * total


def test_a_place_of_a_batch_does_not_depend_on_the_other_pictures(
    trained_batch: tuple[Files, float],
) -> None:
    """Places differ from each other in their last digits; one place does not."""
    files, _ = trained_batch
    frames = list(harness.frames())
    first = frames[0:4]
    others_after = [*frames[0:2], *frames[10:12]]  # the places 0 and 1 again
    others_before = [*frames[20:22], *frames[2:4]]  # the places 2 and 3 again
    alone = [frames[0]]  # a run that is not full: the other places keep old pictures

    given = _run(files, [*first, *others_after, *others_before, *alone], ahead=True)

    for at, same_as in [(4, 0), (5, 1), (10, 2), (11, 3), (12, 0)]:
        np.testing.assert_array_equal(given[at].boxes, given[same_as].boxes)
        np.testing.assert_array_equal(given[at].scores, given[same_as].scores)


def test_the_program_runs_an_engine_of_a_batch(
    trained_batch: tuple[Files, float], tmp_path: Path
) -> None:
    files, _ = trained_batch
    frames = list(harness.frames())
    size = frames[0].shape[1], frames[0].shape[0]
    code = cv2.VideoWriter.fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(tmp_path / "in.mp4"), code, 30, size)
    for frame in frames[:10]:  # two runs and half of one
        writer.write(frame)
    writer.release()

    done = subprocess.run(
        [gpu_tool("inference"), "--infer_cfg", _config(tmp_path, files, "out.mp4", "")],
        capture_output=True,
        timeout=300,
    )

    assert done.returncode == 0, done.stderr.decode()
    assert "the engine takes 4 frames at once" in done.stderr.decode()
    assert "INFO: frames: 10; " in done.stderr.decode()
    written = cv2.VideoCapture(str(tmp_path / "out.mp4"))
    assert written.get(cv2.CAP_PROP_FRAME_COUNT) == 10


def _refused(files: Files) -> str:
    done = subprocess.run(
        [gpu_tool("run_model"), *files, "1", "0", "0"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 1
    return done.stderr


def test_an_engine_of_another_model_is_refused(small: Files, tmp_path: Path) -> None:
    message = _refused(small._replace(model=str(harness.MODEL_FILE)))
    assert "takes images of shape (1, 3, 384, 640) and gives 4 scores" in message
    assert "says (1, 3, 640, 640) and 10 classes." in message

    broken = tmp_path / "broken.engine"
    broken.write_bytes(b"no engine")
    assert "cannot load this engine" in _refused(small._replace(engine=str(broken)))
    missing = str(tmp_path / "missing.engine")
    assert f"{missing}: No such file" in _refused(small._replace(engine=missing))


def test_a_model_that_only_python_runs_is_refused(small: Files) -> None:
    yolox = str(harness.MODEL_FILE.with_name("yolox_x.yaml"))

    assert "Use inference.py for this one." in _refused(small._replace(model=yolox))


def _config(folder: Path, files: Files, output: str, tracker: str) -> str:
    """Write a config file for the video `in.mp4` of the folder; return its path."""
    detector = dict(model=files.model, engine=files.engine, score_thr=0.4)
    content = dict(
        detector=detector,
        input_video=str(folder / "in.mp4"),
        save_video=True,
        save_video_path=str(folder / output),
    )
    path = folder / f"{Path(output).stem}.yaml"
    path.write_text(f"tracker: {{{tracker}}}\n" + yaml.safe_dump(content))
    return str(path)


@pytest.mark.parametrize("tracker", ["", "skip_frame: 2"])
def test_the_program_writes_the_video_of_the_python_program(
    trained: Files,
    tracker: str,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    frames = list(harness.frames())
    size = frames[0].shape[1], frames[0].shape[0]
    code = cv2.VideoWriter.fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(tmp_path / "in.mp4"), code, 30, size)
    for frame in frames:
        writer.write(frame)
    writer.release()
    caplog.set_level(logging.INFO)
    program.run(
        read_config(_config(tmp_path, trained, "python.mp4", tracker)),
        program.load_detector,
    )

    config = _config(tmp_path, trained, "cpp.mp4", tracker)
    done = subprocess.run(
        [gpu_tool("inference"), "--infer_cfg", config],
        capture_output=True,
        timeout=300,
    )

    assert done.returncode == 0, done.stderr.decode()
    assert f"INFO: frames: {len(frames)}; " in done.stderr.decode()
    assert (tmp_path / "cpp.mp4").read_bytes() == (tmp_path / "python.mp4").read_bytes()
