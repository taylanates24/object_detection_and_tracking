"""`inference.py`: what it hands from the detector to the tracker, and its settings."""

import subprocess
import sys
import types

import numpy as np
import pytest
import yaml

from evaluation.runner import ROOT
from tests.golden.harness import import_inference
from tracking import Detections, Tracker, TrackerConfig

inference = import_inference()

CARS = [[100.0, 100.0, 180.0, 180.0], [300.0, 300.0, 380.0, 380.0]]


class Detector:
    """Returns the same detections for every image."""

    def __init__(self, boxes: list, labels: list, scores: list) -> None:
        self.found = Detections(
            np.array(boxes, np.float32).reshape(-1, 4),
            np.array(scores, np.float32),
            np.array(labels, np.int32),
        )

    def detect(self, image: np.ndarray | None) -> Detections:
        return self.found


def test_the_program_is_imported_without_the_packages_of_the_model() -> None:
    """A new process, because other tests stub the `detector` module."""
    code = "import sys, inference; assert 'detector' not in sys.modules"

    done = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True
    )

    assert done.returncode == 0, done.stderr


def test_the_tracker_gets_what_the_detector_found() -> None:
    detector = Detector(CARS, [3, 7], [0.9, 0.6])

    tracks = inference.process_frame(None, detector, Tracker(), 1 / 30)

    assert tracks.labels.tolist() == [3, 7]
    assert tracks.scores.tolist() == pytest.approx([0.9, 0.6])
    assert tracks.boxes.tolist() == CARS


def test_a_skipped_frame_loses_nothing_and_an_empty_one_does() -> None:
    tracker = Tracker()
    seen = Detector(CARS, [2, 2], [0.9, 0.9])
    inference.process_frame(None, seen, tracker, 1 / 30)

    skipped = inference.process_frame(None, None, tracker, 1 / 30)
    empty = inference.process_frame(None, Detector([], [], []), tracker, 1 / 30)

    assert skipped.lost.tolist() == [False, False]
    assert empty.lost.tolist() == [True, True]


def test_the_detector_runs_on_every_third_frame_after_two_skipped_ones() -> None:
    settings = inference.read_settings({"skip_frame": 2}, "x.yaml")

    ran = [settings.detects_on(number) for number in range(7)]

    assert ran == [True, False, False, True, False, False, True]


def test_the_config_of_the_repository_states_the_defaults() -> None:
    section = yaml.safe_load((ROOT / "inference.yaml").read_text())["tracker"]

    settings = inference.read_settings(section, "inference.yaml")

    assert settings == inference.read_settings({}, "inference.yaml")
    assert settings == inference.Settings(TrackerConfig(), 0.1, 0)
    assert sorted(section) == sorted(inference.KEYS)


def test_every_setting_can_be_set() -> None:
    section = {
        "iou_threshold": 0.5,
        "min_hits": 4,
        "max_age": 2.5,
        "keep_lost": 0.3,
        "skip_frame": 1,
    }

    settings = inference.read_settings(section, "x.yaml")

    config = TrackerConfig(iou_threshold=0.5, min_hits=4, max_age=2.5)
    assert settings == inference.Settings(config, 0.3, 1)


def test_a_config_of_the_first_tracker_is_refused() -> None:
    section = {"max_age": 3, "min_hits": 1, "skip_frame": 0, "iou_thr": 0.3}

    with pytest.raises(SystemExit) as refused:
        inference.read_settings(section, "old.yaml")

    message = str(refused.value)
    assert message.startswith("old.yaml:")
    assert "Rename iou_thr to iou_threshold" in message
    assert "max_age is now in seconds, not frames" in message
    assert "min_hits counts the first detection" in message


def test_a_key_that_is_not_known_is_refused() -> None:
    with pytest.raises(SystemExit, match=r"unknown tracker key max_gae\..*\(seconds\)"):
        inference.read_settings({"max_gae": 1}, "x.yaml")


SECONDS = "a number of seconds, 0 or more"


@pytest.mark.parametrize(
    "key, value, expected",
    [
        ("iou_threshold", 2, "a number above 0, at most 1"),
        ("iou_threshold", 0, "a number above 0, at most 1"),
        ("min_hits", 0, "a whole number, 1 or more"),
        ("min_hits", 1.5, "a whole number, 1 or more"),
        ("max_age", -1, SECONDS),
        ("max_age", "1s", SECONDS),
        ("max_age", None, SECONDS),
        ("max_age", True, SECONDS),
        ("max_age", float("nan"), SECONDS),
        ("max_age", float("inf"), SECONDS),
        ("keep_lost", -1, SECONDS),
        ("skip_frame", -1, "a whole number of frames, 0 or more"),
        ("skip_frame", 0.5, "a whole number of frames, 0 or more"),
    ],
)
def test_a_value_that_makes_no_sense_is_refused(
    key: str, value: object, expected: str
) -> None:
    with pytest.raises(SystemExit) as refused:
        inference.read_settings({key: value}, "x.yaml")

    message = f"x.yaml: tracker key {key} is {value!r}; it must be {expected}."
    assert str(refused.value) == message


@pytest.mark.parametrize(
    "key, value",
    [
        ("iou_threshold", 1),
        ("min_hits", 1),
        ("max_age", 0),
        ("max_age", 3),
        ("keep_lost", 0),
        ("skip_frame", 0),
    ],
)
def test_the_ends_of_the_ranges_are_accepted(key: str, value: int) -> None:
    inference.read_settings({key: value}, "x.yaml")


@pytest.mark.parametrize("fps", [0.0, -1.0, float("nan"), float("inf")])
def test_a_video_without_a_frame_rate_is_refused(fps: float) -> None:
    cap = types.SimpleNamespace(get=lambda prop: fps)

    with pytest.raises(SystemExit, match="in.mp4: the frame rate reads as"):
        inference.frame_time(cap, "in.mp4")


def test_the_time_of_a_frame_comes_from_the_video() -> None:
    cap = types.SimpleNamespace(get=lambda prop: 25.0)

    assert inference.frame_time(cap, "in.mp4") == 0.04


def test_every_track_is_drawn_in_the_colour_of_its_class() -> None:
    image = np.zeros((400, 400, 3), np.uint8)
    tracks = inference.process_frame(
        None, Detector(CARS, [0, 1], [0.9, 0.9]), Tracker(), 1 / 30
    )

    inference.draw_tracks(image, tracks, ("a", "b"), [(1, 2, 3), (4, 5, 6)])

    assert image[140, 100].tolist() == [1, 2, 3]  # the left edge of each box
    assert image[340, 300].tolist() == [4, 5, 6]
