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

ROOT = Path(__file__).resolve().parents[2]
FRAMES = 3
SIZE = 64


class FakeDetector:
    def __init__(self, **kwargs: object) -> None:
        self.detector = types.SimpleNamespace(CLASSES=kwargs["class_names"])

    def detect_image(self, image: np.ndarray) -> tuple:
        assert image is not None, "the detector was called without a frame"
        box = np.array([10, 10, 50, 50], np.float32)
        return [box], np.array([2]), np.array([0.9], np.float32)


class FakeCapture:
    """A video of `FRAMES` black frames that, like OpenCV, stays open at its end."""

    def __init__(self, path: str) -> None:
        self.left = FRAMES
        self.released = False

    def get(self, prop: int) -> float:
        return float(SIZE)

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


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="the end of the video is not checked",
)
def test_video_ends_cleanly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(
        "tracker: {max_age: 3, min_hits: 1, skip_frame: 0, iou_thr: 0.3}\n"
        "detector: {checkpoint_path: x, config: x, score_thr: 0.4}\n"
        "input_video: in.mp4\nsave_video: true\nsave_video_path: out.mp4\n"
    )
    writers: list = []

    def make_writer(*args: object) -> FakeWriter:
        writers.append(FakeWriter())
        return writers[-1]

    detector = types.ModuleType("detector")
    detector.Detector = FakeDetector
    monkeypatch.setitem(sys.modules, "detector", detector)
    monkeypatch.setitem(sys.modules, "tkinter", types.ModuleType("tkinter"))
    monkeypatch.setattr(cv2, "VideoCapture", FakeCapture)
    monkeypatch.setattr(cv2, "VideoWriter", make_writer)
    monkeypatch.setattr(sys, "argv", ["inference.py", "--infer_cfg", str(config)])

    runpy.run_path(str(ROOT / "inference.py"), run_name="__main__")

    assert [(writer.frames, writer.released) for writer in writers] == [(FRAMES, True)]
