"""`inference.py`: what it hands from the detector to the tracker, and draws."""

import subprocess
import sys
import types

import numpy as np
import pytest

from evaluation.runner import ROOT
from tests.golden.harness import import_inference
from tracking import Detections, Tracker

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
