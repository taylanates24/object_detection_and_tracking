"""The bugs the first tracker had, as behaviour that `tracking.Tracker` must have.

Each test is the counterpart of one in this folder for the first tracker.
"""

import numpy as np
import pytest

from motkit.tracking import Detections, MotionNoise, Tracker, TrackerConfig, Tracks

DT = 1 / 30
NAN = float("nan")
INF = float("inf")


def _car(x: float, y: float = 100.0) -> list[float]:
    return [y, x, y + 80, x + 80]


def _found(boxes: list[list[float]]) -> Detections:
    count = len(boxes)
    array = np.array(boxes, dtype=float).reshape(count, 4)
    return Detections(array, np.full(count, 0.9), np.full(count, 2))


def _run(frames: list[list[list[float]]], tracker: Tracker | None = None) -> list:
    """Return the tracks after every frame."""
    tracker = tracker or Tracker()
    return [tracker.update(_found(boxes), DT) for boxes in frames]


def _matched(tracks: Tracks) -> list[int]:
    """The ids of the tracks created or matched in this frame."""
    return tracks.ids[~tracks.lost].tolist()


def test_a_dead_track_is_removed() -> None:
    after = _run([[_car(100)]] + [[]] * 31)

    assert after[30].ids.tolist() == [0]  # max_age is 1 s: 30 frames
    assert after[31].ids.tolist() == []


def test_live_tracks_have_distinct_ids() -> None:
    newcomers = [_car(100 + 150 * i, 400) for i in range(5)]

    after = _run([[_car(100)]] + [[]] * 89 + [newcomers])

    assert after[-1].ids.tolist() == [1, 2, 3, 4, 5]


def test_a_track_older_than_max_age_is_not_revived() -> None:
    after = _run([[_car(100)]] + [[]] * 40 + [[_car(100)]])

    assert after[-1].ids.tolist() == [1]


def test_a_slow_object_is_followed() -> None:
    frames = [[_car(100 + 0.6 * frame)] for frame in range(90)] + [[]] * 10

    after = _run(frames)

    # unseen for 10 frames, the box goes on at 0.6 pixels per frame
    assert after[-1].boxes[0, 1] == pytest.approx(100 + 0.6 * 99, abs=0.5)


def test_the_noise_passed_to_the_tracker_is_used() -> None:
    frames = [[_car(100)], [_car(120)]]
    wild = MotionNoise(acceleration=1000)
    trusting = Tracker(TrackerConfig(motion_noise=wild))

    usual, other = _run(frames), _run(frames, trusting)

    assert usual[-1].boxes[0, 1] < other[-1].boxes[0, 1] - 1


def test_a_box_without_area_does_not_cost_the_others_their_id() -> None:
    broken = [400.0, 400.0, 480.0, 399.0]  # x2 = x1 - 1

    after = _run([[_car(100), broken]] * 3)

    assert [_matched(tracks) for tracks in after] == [[0], [0], [0]]


@pytest.mark.parametrize("value", [NAN, INF], ids=["nan", "inf"])
def test_a_box_that_is_not_finite_is_skipped(value: float) -> None:
    broken = [400.0, 400.0, 480.0, value]

    after = _run([[_car(100), broken], [_car(102), broken], [_car(104)]])

    assert [tracks.ids.tolist() for tracks in after] == [[0], [0], [0]]


def test_a_track_lives_through_more_skipped_frames_than_max_age() -> None:
    tracker = Tracker(TrackerConfig(max_age=0.1))

    for frame in range(21):
        found = _found([_car(100)]) if frame % 10 == 0 else None
        tracks = tracker.update(found, DT)

    assert tracks.ids.tolist() == [0]
    assert tracks.visible().ids.tolist() == [0]


def test_objects_that_appear_together_are_numbered_in_detection_order() -> None:
    far = [_car(1000, 600)]
    new = [_car(0), _car(200)]

    after = _run([far, new])

    assert after[-1].ids.tolist() == [0, 1, 2]
    assert after[-1].boxes[1:, 1].tolist() == [0, 200]


def test_thirty_one_new_objects_all_get_ids() -> None:
    newcomers = [[10.0, 40.0 * i, 40.0, 40.0 * i + 30.0] for i in range(31)]

    after = _run([newcomers])

    assert after[0].ids.tolist() == list(range(31))
