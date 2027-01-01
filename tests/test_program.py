"""The program on real video files, with a detector that is not a model.

The videos are made here. Each frame carries its number as a grey square in the lower
right corner; the boxes of the tests stay above it.
"""

import logging
import os
import sys
import types
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
import pytest
import yaml

import inference
from config import DetectorConfig, read_config
from tests.time_limit import limited_time  # noqa: F401 - a fixture
from tracking import Detections
from video import Frame, Video, open_output

pytestmark = pytest.mark.usefixtures("limited_time")

SIZE = (128, 64)  # width, height
FRAMES = 12
FPS = 30
CAR = [5, 20, 44, 100]  # y1, x1, y2, x2
GREY_STEP = 20  # between the squares of two frames


def _make_video(path: Path, fps: float = FPS) -> None:
    code = cv2.VideoWriter.fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), code, fps, SIZE)
    for number in range(FRAMES):
        frame = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
        frame[-16:, -16:] = number * GREY_STEP
        writer.write(frame)
    writer.release()


def _read_video(path: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    frames = []
    while True:
        found, frame = capture.read()
        if not found:
            break
        frames.append(frame)
    capture.release()
    return frames


def _number(frame: np.ndarray) -> int:
    return round(float(frame[-12:-4, -12:-4].mean()) / GREY_STEP)


def _has_a_drawing(frame: np.ndarray) -> bool:
    return bool(frame[:-16].max() > 60)


class Detector:
    """Reports `boxes(number)` for the frame with this number, all of them cars."""

    class_names = ("pedestrian", "rider", "car")

    def __init__(self, boxes: Callable[[int], list] = lambda number: [CAR]) -> None:
        self.boxes = boxes
        self.seen: list[int] = []  # the numbers of the frames it was given

    def detect(self, image: np.ndarray) -> Detections:
        self.seen.append(_number(image))
        boxes = self.boxes(self.seen[-1])
        return Detections(
            np.array(boxes, np.float32).reshape(-1, 4),
            np.full(len(boxes), 0.9, np.float32),
            np.full(len(boxes), 2),
        )


class Early(Detector):
    """Works on a frame as soon as it is started; notes the order in `log`.

    With `late`, an error on a frame shows when its detections are asked for.
    """

    def __init__(
        self,
        boxes: Callable[[int], list] = lambda number: [CAR],
        late: bool = False,
    ) -> None:
        super().__init__(boxes)
        self.late = late
        self.log: list[str] = []
        self.running: int | None = None

    def start(self, image: np.ndarray) -> "Started":
        self.wait()
        number = _number(image)
        self.log.append(f"start {number}")
        error = found = None
        try:
            found = super().detect(image)
        except RuntimeError as failure:
            if not self.late:
                raise
            error = failure
        self.running = number
        return Started(self, number, found, error)

    def wait(self) -> None:
        if self.running is not None:
            self.log.append(f"wait {self.running}")
            self.running = None

    def detect(self, image: np.ndarray) -> Detections:
        raise AssertionError("the program did not start on the frame")


class Started(NamedTuple):
    """What finds the objects in the frame that `Early` was started on."""

    detector: Early
    number: int
    found: Detections | None
    error: RuntimeError | None

    def detect(self, image: np.ndarray) -> Detections:
        assert _number(image) == self.number
        if self.detector.running == self.number:
            self.detector.wait()
        self.detector.log.append(f"detect {self.number}")
        if self.error:
            raise self.error
        assert self.found is not None
        return self.found


both_kinds = pytest.mark.parametrize("kind", [Detector, Early])


def _write_config(
    folder: Path, tracker: str = "", save: bool = True, **files: str
) -> str:
    """Write a config file for the videos `in.mp4` and `out.mp4` of the folder."""
    values = {
        "input_video": str(folder / "in.mp4"),
        "save_video": save,
        "save_video_path": str(folder / "out.mp4"),
        **files,
    }
    config = folder / "config.yaml"
    config.write_text(
        f"tracker: {{{tracker}}}\n"
        "detector: {model: model.yaml, engine: model.engine, score_thr: 0.4}\n"
        + yaml.safe_dump(values)
    )
    return str(config)


@pytest.fixture
def program(tmp_path: Path) -> Callable:
    """Run the program on a video in `tmp_path`; return the frames it wrote."""

    def run(detector: Detector, tracker: str = "", save: bool = True) -> list:
        out = tmp_path / "out.mp4"
        if not (tmp_path / "in.mp4").exists():
            _make_video(tmp_path / "in.mp4")
        config = read_config(_write_config(tmp_path, tracker, save))
        inference.run(config, lambda section: detector)
        return _read_video(out) if out.exists() else []

    return run


@both_kinds
def test_every_frame_is_written_at_the_size_of_the_input(
    program: Callable, kind: type[Detector]
) -> None:
    frames = program(kind())

    assert [_number(frame) for frame in frames] == list(range(FRAMES))
    assert frames[0].shape == (SIZE[1], SIZE[0], 3)


@both_kinds
def test_the_box_is_drawn_where_the_object_is_once_it_is_confirmed(
    program: Callable, kind: type[Detector]
) -> None:
    frames = program(kind())

    y1, x1, y2, x2 = CAR
    bottom = [frame[y2, (x1 + x2) // 2].max() > 60 for frame in frames]
    assert bottom == [False] + [True] * (FRAMES - 1)
    for frame in frames[1:]:
        assert frame[(y1 + y2) // 2, x1].max() > 60  # the left edge
        assert frame[30, 60].max() < 60  # inside, below the text


def test_a_frame_without_objects_is_written_as_it_is(
    program: Callable, tmp_path: Path
) -> None:
    frames = program(Detector(lambda number: []))

    for before, after in zip(_read_video(tmp_path / "in.mp4"), frames, strict=True):
        assert np.abs(before.astype(int) - after.astype(int)).mean() < 2


@both_kinds
def test_the_detector_gets_only_the_frames_that_are_not_skipped(
    program: Callable, kind: type[Detector]
) -> None:
    detector = kind()

    program(detector, "skip_frame: 2")

    assert detector.seen == [0, 3, 6, 9]


def _moving(number: int) -> list:
    """One car, 4 px a frame further right."""
    return [[10, 10 + 4 * number, 44, 50 + 4 * number]]


@pytest.mark.parametrize("tracker", ["", "skip_frame: 1", "skip_frame: 4"])
def test_a_detector_that_starts_early_changes_no_frame(
    program: Callable, tracker: str
) -> None:
    expected = program(Detector(_moving), tracker)

    frames = program(Early(_moving), tracker)

    assert [_number(frame) for frame in frames] == list(range(FRAMES))
    assert sum(map(_has_a_drawing, expected)) >= FRAMES - 5
    np.testing.assert_array_equal(frames, expected)


@both_kinds
def test_a_frame_that_was_written_is_not_touched_again(
    program: Callable, monkeypatch: pytest.MonkeyPatch, kind: type[Detector]
) -> None:
    """Its image may be used for another frame then; here it turns white at once."""

    def written(spoil: bool) -> list[np.ndarray]:
        images = []

        @contextmanager
        def kept(path: str, source: Video) -> Iterator[types.SimpleNamespace]:
            with open_output(None, source) as output:

                def write(frame: Frame) -> None:
                    images.append(frame.image.copy())
                    if spoil:
                        frame.image[:] = 255
                    output.write(frame)

                yield types.SimpleNamespace(write=write)

        monkeypatch.setattr(inference, "open_output", kept)
        program(kind(_moving))
        return images

    expected = written(spoil=False)

    assert [_number(image) for image in expected] == list(range(FRAMES))
    np.testing.assert_array_equal(written(spoil=True), expected)


def test_the_next_frame_is_started_before_one_is_tracked(program: Callable) -> None:
    detector = Early()

    program(detector)

    expected = ["start 0"]
    for number in range(1, FRAMES):
        expected += [f"wait {number - 1}", f"start {number}", f"detect {number - 1}"]
    last = FRAMES - 1
    assert detector.log == [*expected, f"wait {last}", f"detect {last}"]


@pytest.mark.parametrize("error", [ValueError, KeyboardInterrupt])
def test_what_was_started_is_waited_for_when_the_program_stops(
    program: Callable,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: type[BaseException],
) -> None:
    detector = Early()
    draw = inference.draw_tracks

    def stops_at_frame_3(frame: np.ndarray, *rest: object) -> None:
        if _number(frame) == 3:
            raise error("no pen")
        draw(frame, *rest)

    monkeypatch.setattr(inference, "draw_tracks", stops_at_frame_3)

    with pytest.raises(error, match="no pen") as failed:
        program(detector)

    # the traceback keeps the generators alive, so `run` itself has to close them
    assert failed.traceback
    assert detector.log[-2:] == ["detect 3", "wait 4"]
    written = _read_video(tmp_path / "out.mp4")
    assert [_number(frame) for frame in written] == [0, 1, 2]


@pytest.mark.parametrize("count", [0, 1, 2])
def test_a_short_video_is_worked_on_to_its_end(count: int) -> None:
    frames = [
        Frame(n, n / FPS, np.full((32, 32, 3), GREY_STEP * n, np.uint8))
        for n in range(count)
    ]
    detector = Early()

    started = inference.start_on_each(frames, detector, lambda number: True)
    found = [
        (_number(frame.image), len(finder.detect(frame.image).labels))
        for frame, finder in inference.look_ahead(started)
    ]

    assert found == [(number, 1) for number in range(count)]


def test_no_file_is_written_without_save_video(
    program: Callable, tmp_path: Path
) -> None:
    program(Detector(), save=False)

    assert not (tmp_path / "out.mp4").exists()


def test_skipped_frames_longer_than_max_age_leave_no_gap(program: Callable) -> None:
    frames = program(Detector(), "max_age: 0.1, skip_frame: 4")

    # detected on frames 0, 5 and 10: confirmed on frame 5 and drawn from then on
    assert sum(map(_has_a_drawing, frames)) == FRAMES - 5


@pytest.mark.parametrize("keep_lost, drawn", [(0.0, 3), (0.1, 6), (1.0, 11)])
def test_the_box_of_a_lost_object_is_drawn_for_keep_lost_seconds(
    program: Callable, keep_lost: float, drawn: int
) -> None:
    first_four = Detector(lambda number: [CAR] if number < 4 else [])

    frames = program(first_four, f"keep_lost: {keep_lost}")

    assert sum(map(_has_a_drawing, frames)) == drawn


@pytest.mark.parametrize(
    "setting, drawn",
    [("", 10), ("min_hits: 4", 8), ("max_age: 0.1", 9), ("iou_threshold: 0.9", 0)],
)
def test_the_tracker_gets_the_settings_of_the_config(
    program: Callable, setting: str, drawn: int
) -> None:
    def moving(number: int) -> list:
        """4 px a frame, and not found on frames 4 to 7."""
        box = [10, 10 + 4 * number, 44, 50 + 4 * number]
        return [] if 4 <= number < 8 else [box]

    frames = program(Detector(moving), setting)

    assert sum(map(_has_a_drawing, frames)) == drawn


@pytest.mark.parametrize("late", [None, False, True])
def test_the_video_written_up_to_an_error_can_be_read(
    program: Callable, tmp_path: Path, late: bool | None
) -> None:
    """The error of a detector, and of one that starts early: at the start or after."""

    def stops_at_frame_5(number: int) -> list:
        if number == 5:
            raise RuntimeError("the model failed")
        return [CAR]

    with pytest.raises(RuntimeError, match="the model failed") as failed:
        if late is None:
            program(Detector(stops_at_frame_5))
        else:
            program(Early(stops_at_frame_5, late))

    # the traceback keeps the frames of `run` alive, so only its blocks close the file
    assert failed.traceback
    assert [_number(frame) for frame in _read_video(tmp_path / "out.mp4")] == [
        0,
        1,
        2,
        3,
        4,
    ]


def _stub_engine(
    monkeypatch: pytest.MonkeyPatch, input_shape: tuple, classes: int
) -> list[str]:
    """Stand in for TensorRT; return the engine files that were asked for."""
    asked: list[str] = []

    class Engine:
        def __init__(self, path: str) -> None:
            asked.append(path)
            self.input_shape = input_shape
            self.classes = classes

        def __call__(self, images: np.ndarray) -> tuple:
            boxes = np.array([[[0, 0, 10, 10], [20, 20, 30, 30]]], np.float32)
            return boxes, np.array([[[0.3, 0.1], [0.1, 0.2]]], np.float32)

    stub = types.ModuleType("detection.trt_engine")
    stub.TrtEngine = Engine
    monkeypatch.setitem(sys.modules, "detection.trt_engine", stub)
    return asked


def _detector_section(
    folder: Path, score_thr: float = 0.25, resampling: str = "cv2"
) -> DetectorConfig:
    """A model of two classes with an input 32 high and 64 wide."""
    model = folder / "model.yaml"
    values = dict(classes=["bus", "car"], height=32, width=64, resize="stretch")
    values.update(pad_value=None, channels="bgr", divide_by=1, nms_iou=None)
    values.update(resampling=resampling)
    model.write_text(yaml.safe_dump(values))
    return DetectorConfig(str(model), "model.engine", score_thr)


def test_the_detector_section_makes_the_detector(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = _stub_engine(monkeypatch, (1, 3, 32, 64), 2)

    detector = inference.load_detector(_detector_section(tmp_path))

    assert asked == ["model.engine"]
    assert detector.class_names == ("bus", "car")
    found = detector.detect(np.zeros((32, 64, 3), np.uint8))
    assert found.scores.tolist() == pytest.approx([0.3])  # 0.2 is under score_thr


def test_a_model_trained_with_pillow_prepares_its_input_on_the_gpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_engine(monkeypatch, (1, 3, 32, 64), 2)
    made = []
    stub = types.ModuleType("detection.cuda_detector")
    stub.CudaDetector = lambda *arguments: made.append(arguments) or "on the GPU"
    monkeypatch.setitem(sys.modules, "detection.cuda_detector", stub)

    section = _detector_section(tmp_path, resampling="pil")

    assert inference.load_detector(section) == "on the GPU"
    ((model, engine, score_thr),) = made
    assert (model.resampling, engine.classes, score_thr) == ("pil", 2, 0.25)


@pytest.mark.parametrize("shape, classes", [((1, 3, 64, 32), 2), ((1, 3, 32, 64), 3)])
def test_an_engine_of_another_model_stops_the_program(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shape: tuple, classes: int
) -> None:
    _stub_engine(monkeypatch, shape, classes)
    section = _detector_section(tmp_path)

    with pytest.raises(SystemExit, match="model.engine takes images of shape"):
        inference.load_detector(section)


def test_the_command_line_names_the_config_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """There is no input video, so the program stops before it loads the model."""
    config = _write_config(tmp_path)
    monkeypatch.delitem(sys.modules, "detection.trt_engine", raising=False)

    with pytest.raises(SystemExit, match="in.mp4: cannot be opened"):
        inference.main(["--infer_cfg", config])

    assert "detection.trt_engine" not in sys.modules


def _stops_before_the_model(folder: Path, message: str, **files: str) -> None:
    """The program stops with the message and never asks for the detector."""
    config = read_config(_write_config(folder, **files))
    loaded: list = []

    def load(section: DetectorConfig) -> Detector:
        loaded.append(section)
        return Detector()

    with pytest.raises(SystemExit, match=message):
        inference.run(config, load)

    assert loaded == []


@pytest.mark.parametrize("content", [None, b"not a video"])
def test_an_input_that_cannot_be_opened_stops_the_program(
    tmp_path: Path, content: bytes | None
) -> None:
    if content is not None:
        (tmp_path / "in.mp4").write_bytes(content)

    _stops_before_the_model(tmp_path, "in.mp4: cannot be opened")


def test_a_missing_output_folder_stops_the_program(tmp_path: Path) -> None:
    _make_video(tmp_path / "in.mp4")
    out = str(tmp_path / "results" / "out.mp4")

    _stops_before_the_model(tmp_path, "there is no folder", save_video_path=out)


@pytest.mark.parametrize("spelled", ["in.mp4", "link.mp4", "sub/../in.mp4"])
def test_the_input_video_is_not_overwritten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spelled: str
) -> None:
    _make_video(tmp_path / "in.mp4")
    (tmp_path / "link.mp4").symlink_to("in.mp4")
    (tmp_path / "sub").mkdir()
    monkeypatch.chdir(tmp_path)  # the output is given as a relative path
    before = (tmp_path / "in.mp4").read_bytes()

    _stops_before_the_model(tmp_path, "is the input video", save_video_path=spelled)

    assert (tmp_path / "in.mp4").read_bytes() == before


@pytest.mark.skipif(os.geteuid() == 0, reason="root may write anything")
@pytest.mark.parametrize("closed", ["folder", "out.mp4"])
def test_an_output_without_the_right_to_write_stops_the_program(
    tmp_path: Path, closed: str
) -> None:
    _make_video(tmp_path / "in.mp4")
    (tmp_path / "folder").mkdir()
    out = tmp_path / closed
    if closed == "folder":
        out.chmod(0o500)
        out = out / "out.mp4"
    else:
        out.write_bytes(b"an older video")
        out.chmod(0o400)

    _stops_before_the_model(tmp_path, "no right to write", save_video_path=str(out))


def test_a_folder_as_the_output_stops_the_program(tmp_path: Path) -> None:
    _make_video(tmp_path / "in.mp4")

    _stops_before_the_model(tmp_path, "is a folder", save_video_path=str(tmp_path))


def test_a_model_that_does_not_load_leaves_the_old_output(tmp_path: Path) -> None:
    _make_video(tmp_path / "in.mp4")
    (tmp_path / "out.mp4").write_bytes(b"an older video")

    def load(section: DetectorConfig) -> Detector:
        raise RuntimeError("no such model")

    with pytest.raises(RuntimeError, match="no such model"):
        inference.run(read_config(_write_config(tmp_path)), load)

    assert (tmp_path / "out.mp4").read_bytes() == b"an older video"


def test_nvenc_is_not_in_the_python_program(tmp_path: Path) -> None:
    _make_video(tmp_path / "in.mp4")
    (tmp_path / "out.mp4").write_bytes(b"an older video")

    _stops_before_the_model(
        tmp_path, "nvenc is only in the C\\+\\+ program", save_video_encoder="nvenc"
    )

    assert (tmp_path / "out.mp4").read_bytes() == b"an older video"


def test_the_encoder_does_not_matter_without_an_output(tmp_path: Path) -> None:
    _make_video(tmp_path / "in.mp4")
    config = _write_config(tmp_path, save=False, save_video_encoder="nvenc")

    inference.run(read_config(config), lambda section: Detector())

    assert not (tmp_path / "out.mp4").exists()


def test_a_name_without_a_video_format_stops_the_program(tmp_path: Path) -> None:
    _make_video(tmp_path / "in.mp4")
    out = tmp_path / "notes.txt"
    out.write_bytes(b"notes")
    config = read_config(_write_config(tmp_path, save_video_path=str(out)))

    with pytest.raises(SystemExit, match="notes.txt: cannot be written as a video"):
        inference.run(config, lambda section: Detector())

    assert out.read_bytes() == b"notes"


@pytest.mark.parametrize("fps", [5, 25, 29.97, 60])
def test_the_video_is_written_at_the_frame_rate_of_the_input(
    tmp_path: Path, fps: float
) -> None:
    _make_video(tmp_path / "in.mp4", fps)

    inference.run(read_config(_write_config(tmp_path)), lambda section: Detector())

    capture = cv2.VideoCapture(str(tmp_path / "out.mp4"))
    assert capture.get(cv2.CAP_PROP_FPS) == pytest.approx(fps)
    capture.release()


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


def test_a_run_ends_with_one_line_about_it(
    program: Callable,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)

    program(Detector())

    (line,) = [record.getMessage() for record in caplog.records]
    assert line.startswith(f"frames: {FRAMES}; ")
    assert line.endswith(" frames a second")
    assert float(line.split()[2]) > 0
    assert capsys.readouterr().out == ""  # nothing for every frame


def test_dropped_detections_are_warned_about(
    program: Callable, caplog: pytest.LogCaptureFixture
) -> None:
    broken = [float("nan")] * 4

    program(Detector(lambda number: [CAR, broken] if number in (3, 4) else [CAR]))

    (warning,) = _warnings(caplog)
    assert warning.startswith("dropped detections: 2 ")


def test_a_video_that_ends_too_early_is_warned_about(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Half of an AVI file: its header still says how many frames it had."""
    source = tmp_path / "cut.avi"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter.fourcc(*"MJPG"), FPS, SIZE)
    noise = np.random.default_rng(0)
    for _ in range(FRAMES):
        writer.write(noise.integers(0, 255, (SIZE[1], SIZE[0], 3), np.uint8))
    writer.release()
    source.write_bytes(source.read_bytes()[: source.stat().st_size // 2])
    config = _write_config(tmp_path, save=False, input_video=str(source))

    inference.run(read_config(config), lambda section: Detector(lambda number: []))

    (warning,) = _warnings(caplog)
    assert f"of the {FRAMES} frames" in warning


def test_a_video_without_a_frame_is_warned_about(
    caplog: pytest.LogCaptureFixture,
) -> None:
    inference.report(frames=0, expected=0, seconds=0.0, dropped=0)

    assert _warnings(caplog) == ["no frame could be read"]
