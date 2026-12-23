"""The video loop of `inference.py`, run with a fake detector, capture and writer.

No video file or codec is involved.
"""

import runpy
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest

import utils
from tracking import Detections

ROOT = Path(__file__).resolve().parents[2]
FRAMES = 12
SIZE = 64


def _cars(boxes: list) -> Detections:
    """What a detector reports for these boxes, all of them of class 2."""
    return Detections(
        np.array(boxes, np.float32).reshape(-1, 4),
        np.full(len(boxes), 0.9, np.float32),
        np.full(len(boxes), 2),
    )


class FakeDetector:
    class_names = ("pedestrian", "rider", "car")

    def __init__(self, **kwargs: object) -> None:
        pass

    def detect(self, image: np.ndarray) -> Detections:
        assert image is not None, "the detector was called without a frame"
        return _cars([[10, 10, 50, 50]])


class FakeCapture:
    """A video of `FRAMES` black frames that, like OpenCV, stays open at its end."""

    fps = 30.0

    def __init__(self, path: str) -> None:
        self.left = FRAMES
        self.released = False

    def get(self, prop: int) -> float:
        return self.fps if prop == cv2.CAP_PROP_FPS else float(SIZE)

    def isOpened(self) -> bool:
        return not self.released

    def read(self) -> tuple:
        if self.left == 0:
            return False, None
        self.left -= 1
        return True, np.zeros((SIZE, SIZE, 3), np.uint8)

    def release(self) -> None:
        self.released = True


class FakeWriter:
    def __init__(self, *args: object) -> None:
        self.frames = 0
        self.released = False

    def write(self, frame: np.ndarray) -> None:
        self.frames += 1

    def release(self) -> None:
        self.released = True


def _run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tracker: str) -> list:
    """Run `inference.py` on the fake video; return its writers."""
    config = tmp_path / "config.yaml"
    config.write_text(
        f"tracker: {{{tracker}}}\n"
        "detector: {checkpoint_path: x, config: x, score_thr: 0.4}\n"
        "input_video: in.mp4\nsave_video: true\nsave_video_path: out.mp4\n"
    )
    writers: list = []

    def make_writer(*args: object) -> FakeWriter:
        writers.append(FakeWriter())
        return writers[-1]

    detector = types.ModuleType("detector")
    detector.MmdetDetector = FakeDetector
    monkeypatch.setitem(sys.modules, "detector", detector)
    monkeypatch.setattr(cv2, "VideoCapture", FakeCapture)
    monkeypatch.setattr(cv2, "VideoWriter", make_writer)
    monkeypatch.setattr(sys, "argv", ["inference.py", "--infer_cfg", str(config)])

    runpy.run_path(str(ROOT / "inference.py"), run_name="__main__")
    return writers


def test_video_ends_cleanly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    writers = _run(tmp_path, monkeypatch, "")

    assert [(writer.frames, writer.released) for writer in writers] == [(FRAMES, True)]


def test_skipped_frames_longer_than_max_age_leave_no_gap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    drawn: list = []
    monkeypatch.setattr(
        utils, "draw_boxes", lambda image, box, *rest: drawn.append(box)
    )

    _run(tmp_path, monkeypatch, "max_age: 0.1, skip_frame: 4")

    # detected on frames 0, 5 and 10: confirmed on frame 5 and drawn from then on
    assert len(drawn) == FRAMES - 5


@pytest.mark.parametrize("keep_lost, drawn", [(0.0, 3), (0.1, 6), (1.0, 11)])
def test_the_box_of_a_lost_object_is_drawn_for_keep_lost_seconds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, keep_lost: float, drawn: int
) -> None:
    boxes: list = []
    calls: list = []

    def detect(self: FakeDetector, image: np.ndarray) -> Detections:
        """Find the object in the first four frames only."""
        calls.append(image)
        return _cars([[10, 10, 50, 50]] if len(calls) <= 4 else [])

    monkeypatch.setattr(FakeDetector, "detect", detect)
    monkeypatch.setattr(
        utils, "draw_boxes", lambda image, box, *rest: boxes.append(box)
    )

    _run(tmp_path, monkeypatch, f"keep_lost: {keep_lost}")

    assert len(boxes) == drawn


@pytest.mark.parametrize(
    "setting, drawn",
    [("", 10), ("min_hits: 4", 8), ("max_age: 0.1", 9), ("iou_threshold: 0.9", 0)],
)
def test_the_tracker_gets_the_settings_of_the_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, setting: str, drawn: int
) -> None:
    boxes: list = []
    calls: list = []

    def detect(self: FakeDetector, image: np.ndarray) -> Detections:
        """Find an object that moves 4 px a frame, but not on frames 4 to 7."""
        frame = len(calls)
        calls.append(image)
        box = [10, 10 + 4 * frame, 50, 50 + 4 * frame]
        return _cars([] if 4 <= frame < 8 else [box])

    monkeypatch.setattr(FakeDetector, "detect", detect)
    monkeypatch.setattr(
        utils, "draw_boxes", lambda image, box, *rest: boxes.append(box)
    )

    _run(tmp_path, monkeypatch, setting)

    assert len(boxes) == drawn


def test_a_video_without_a_frame_rate_stops_before_the_model_is_loaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def load(**kwargs: object) -> None:
        raise AssertionError("the detector was loaded")

    monkeypatch.setattr(FakeCapture, "fps", 0.0)
    monkeypatch.setattr(FakeDetector, "__init__", load)

    with pytest.raises(SystemExit, match="the frame rate reads as 0.0"):
        _run(tmp_path, monkeypatch, "")
