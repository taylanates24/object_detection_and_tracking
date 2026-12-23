"""The program on real video files, with a detector that is not a model.

The videos are made here. Each frame carries its number as a grey square in the lower
right corner; the boxes of the tests stay above it.
"""

import sys
import types
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

import inference
from config import DetectorConfig, read_config
from tracking import Detections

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
        "detector: {checkpoint_path: model.pth, config: model.py, score_thr: 0.4}\n"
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


def test_every_frame_is_written_at_the_size_of_the_input(program: Callable) -> None:
    frames = program(Detector())

    assert [_number(frame) for frame in frames] == list(range(FRAMES))
    assert frames[0].shape == (SIZE[1], SIZE[0], 3)


def test_the_box_is_drawn_where_the_object_is_once_it_is_confirmed(
    program: Callable,
) -> None:
    frames = program(Detector())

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


def test_the_detector_gets_only_the_frames_that_are_not_skipped(
    program: Callable,
) -> None:
    detector = Detector()

    program(detector, "skip_frame: 2")

    assert detector.seen == [0, 3, 6, 9]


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


def test_the_video_written_up_to_an_error_can_be_read(
    program: Callable, tmp_path: Path
) -> None:
    def stops_at_frame_5(number: int) -> list:
        if number == 5:
            raise RuntimeError("the model failed")
        return [CAR]

    with pytest.raises(RuntimeError, match="the model failed") as failed:
        program(Detector(stops_at_frame_5))

    # the traceback keeps the frames of `run` alive, so only its blocks close the file
    assert failed.traceback
    assert [_number(frame) for frame in _read_video(tmp_path / "out.mp4")] == [
        0,
        1,
        2,
        3,
        4,
    ]


def test_the_model_gets_the_detector_section(monkeypatch: pytest.MonkeyPatch) -> None:
    stub = types.ModuleType("detector")
    stub.MmdetDetector = lambda **settings: settings
    monkeypatch.setitem(sys.modules, "detector", stub)

    loaded = inference.load_detector(DetectorConfig("model.pth", "model.py", 0.25))

    assert loaded == {
        "checkpoint_path": "model.pth",
        "model_config_path": "model.py",
        "score_thr": 0.25,
    }


def test_the_command_line_names_the_config_file(tmp_path: Path) -> None:
    """There is no input video, so the program stops before it loads the model."""
    config = _write_config(tmp_path)

    with pytest.raises(SystemExit, match="in.mp4: the frame rate reads as"):
        inference.main(["--infer_cfg", config])

    assert "detector" not in sys.modules
