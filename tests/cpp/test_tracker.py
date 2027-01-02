"""The C++ tracker does what the Python tracker does, to the last bit."""

import numpy as np
import pytest

from motkit.tracking import Detections, Tracker, TrackerConfig
from motkit.tracking.tracker import TIME_TOLERANCE
from tests.cpp.tools import KEEP_LOST, CppTracker
from tests.golden import harness
from tests.golden.scenes import SCENES
from tests.test_tracking_properties import _traffic

Video = list[Detections | None]
NOTHING = Detections(np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int))


@pytest.mark.parametrize("name", sorted(SCENES))
def test_a_golden_scene_gives_the_recorded_tracks(name: str) -> None:
    trackers: list[CppTracker] = []

    def start(config: TrackerConfig) -> CppTracker:
        trackers.append(CppTracker(config))
        return trackers[0]

    lines = harness.record_scene(name, start)

    assert trackers[0].close() == 0
    assert lines == harness.read_lines(harness.tracks_path(name))


def _assert_same(video: Video, dt: float, config: TrackerConfig) -> None:
    """Give both trackers the video and compare all that they return."""
    python = Tracker(config)
    with CppTracker(config) as cpp:
        for found in video:
            expected, tracks = python.update(found, dt), cpp.update(found, dt)
            for name in expected._fields:
                np.testing.assert_array_equal(
                    getattr(tracks, name), getattr(expected, name), name
                )
            shown = expected.ids[cpp.shown]
            assert shown.tolist() == expected.visible(KEEP_LOST).ids.tolist()
            assert cpp.dropped_detections == python.dropped_detections


@pytest.mark.parametrize("seed", range(8))
def test_random_traffic_gives_the_same_bits(seed: int) -> None:
    """With other limits, frame rates and frames without the detector."""
    video: Video = list(_traffic(seed, frames=120))
    video[3 :: 5 + seed] = [None] * len(video[3 :: 5 + seed])
    config = TrackerConfig(
        iou_threshold=[0.2, 0.3, 0.5][seed % 3],
        min_hits=1 + seed % 4,
        max_age=[1.0, 0.1, 0.0][seed % 3],
    )

    _assert_same(video, 1 / [30, 45, 30000 / 1001, 60][seed % 4], config)


def test_a_crowd_gives_the_same_bits() -> None:
    """Many boxes that overlap, so a new pair often moves the ones before it."""
    videos = [_traffic(seed, frames=30) for seed in range(12)]
    together: Video = [
        Detections(*(np.concatenate(column) for column in zip(*frames, strict=True)))
        for frames in zip(*videos, strict=True)
    ]

    _assert_same(together, 1 / 30, TrackerConfig())


@pytest.mark.parametrize("seed", range(20))
def test_equal_boxes_go_to_the_same_tracks(seed: int) -> None:
    """More than one assignment is the best one, and both trackers take the same."""
    rng = np.random.RandomState(seed)
    video: Video = []
    for boxes, scores, labels in _traffic(seed):
        again = np.concatenate([np.arange(len(boxes)), np.arange(len(boxes))[:4]])
        others = rng.randint(0, 3, len(again) - len(boxes))
        twice = np.concatenate([labels, others])
        video.append(Detections(boxes[again], scores[again], twice))

    _assert_same(video, 1 / 30, TrackerConfig())


def test_what_cannot_be_used_is_dropped_and_counted() -> None:
    box = [10.0, 10.0, 50.0, 60.0]
    unusable = np.array(
        [
            box,
            [np.nan, 10, 50, 60],
            [10, 10, np.inf, 60],
            [10, 10, 10, 60],  # no height
            [10, 60, 50, 10],  # turned inside out
            box,
            box,
            [200, 200, 220, 230],
        ]
    )
    scores = np.array([0.9, 0.9, 0.9, 0.9, 0.9, np.nan, np.inf, 0.5])
    found = Detections(unusable, scores, np.arange(8))

    _assert_same([found, found, None, found], 0.04, TrackerConfig())


def _one(box: list[float], score: float = 0.9, label: int = 1) -> Detections:
    return Detections(np.array([box]), np.array([score]), np.array([label]))


def test_a_box_that_shrinks_stops_at_the_least_size() -> None:
    """Its size loses its speed there, which shows when the box is found again."""
    sizes = [30.0, 24.0, 18.0, 12.0, 6.0]
    shrinking = [_one([90 - half, 90 - half, 90 + half, 90 + half]) for half in sizes]
    found_again = _one([80, 80, 100, 100])

    _assert_same(
        [*shrinking, *[None] * 5, *[found_again] * 3],
        0.04,
        TrackerConfig(iou_threshold=0.001),
    )


def test_a_vote_that_ends_in_a_tie_keeps_the_label() -> None:
    box = [10.0, 10, 50, 60]
    labels = [1, 2, 2, 1, 1, 2]

    _assert_same([_one(box, 0.5, label) for label in labels], 0.04, TrackerConfig())


def test_an_age_of_exactly_half_a_frame_more_is_too_old() -> None:
    """Numbers without a rounding error: the age is the limit to the last bit."""
    dt, max_age = 0.125, 0.062501
    assert dt == max_age + dt / 2 - TIME_TOLERANCE
    seen = _one([10, 10, 50, 60])

    _assert_same([seen, NOTHING, seen], dt, TrackerConfig(max_age=max_age))


def test_frames_without_detections() -> None:
    one = _one([0, 0, 9, 9])

    _assert_same([NOTHING, None, one, NOTHING, one], 0.04, TrackerConfig(min_hits=1))


@pytest.mark.parametrize("dt", [0.0, -0.1, float("nan"), float("inf")])
def test_a_time_that_does_not_move_on_is_refused(
    dt: float, capfd: pytest.CaptureFixture[str]
) -> None:
    tracker = CppTracker()

    with pytest.raises(AssertionError, match="ended"):
        tracker.update(None, dt)

    assert tracker.close() == 1
    assert "dt must be a positive number of seconds" in capfd.readouterr().err
