"""`skip_frame` may not be larger than `max_age`: no box would ever be drawn."""

import runpy
import sys
import types
from pathlib import Path

import cv2
import pytest

from tests.golden.harness import record
from tests.golden.scenes import Detection, Settings

ROOT = Path(__file__).resolve().parents[2]


class DetectorReached(Exception):
    """The settings were accepted and the program went on to load the detector."""


def _start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, max_age: int, skip_frame: int
) -> None:
    """Run `inference.py` up to the point where it loads the detector."""
    config = tmp_path / "config.yaml"
    config.write_text(
        f"tracker: {{max_age: {max_age}, min_hits: 1, "
        f"skip_frame: {skip_frame}, iou_thr: 0.3}}\n"
        "detector: {checkpoint_path: x, config: x, score_thr: 0.4}\n"
    )

    def load_detector(**kwargs: object) -> None:
        raise DetectorReached

    def open_video(path: str) -> None:
        raise AssertionError("the video was opened")

    detector = types.ModuleType("detector")
    detector.Detector = load_detector
    monkeypatch.setitem(sys.modules, "detector", detector)
    monkeypatch.setattr(cv2, "VideoCapture", open_video)
    monkeypatch.setattr(sys, "argv", ["inference.py", "--infer_cfg", str(config)])
    runpy.run_path(str(ROOT / "inference.py"), run_name="__main__")


def test_more_skipped_frames_than_max_age_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(SystemExit, match="skip_frame is 4 and max_age is 3"):
        _start(tmp_path, monkeypatch, max_age=3, skip_frame=4)


def test_as_many_skipped_frames_as_max_age_are_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(DetectorReached):
        _start(tmp_path, monkeypatch, max_age=3, skip_frame=3)


def test_a_track_lives_through_max_age_skipped_frames() -> None:
    car = Detection(100, 100, 180, 180, 2, 0.9)
    lines = record([[car]] * 9, Settings(max_age=3, skip_frame=3))
    assert {line.split(",")[2] for line in lines if line.startswith("T,")} == {"0"}
    drawn = [int(line.split(",")[1]) for line in lines if line.startswith("D,")]
    assert drawn == [4, 5, 6, 7, 8]  # from the second detection on, without a gap
