"""The life of a track in `tracking.Tracker`: birth, confirmation, loss and removal."""

import re

import numpy as np
import pytest

from motkit.tracking import Detections, MotionNoise, Tracker, TrackerConfig, Tracks

DT = 1 / 30


def _car(x: float, y: float = 100.0) -> list[float]:
    return [y, x, y + 80, x + 80]


def _found(*boxes: list[float], labels=None, scores=None) -> Detections:
    count = len(boxes)
    return Detections(
        np.array(boxes, dtype=float).reshape(count, 4),
        np.array([0.9] * count if scores is None else scores, dtype=float),
        np.array([2] * count if labels is None else labels, dtype=int),
    )


def _nothing() -> Detections:
    return _found()


def _seen_twice(tracker: Tracker, dt: float = DT) -> Tracks:
    """Let the tracker confirm one car at x = 100."""
    tracker.update(_found(_car(100)), dt)
    return tracker.update(_found(_car(100)), dt)


def test_a_new_detection_starts_an_unconfirmed_track() -> None:
    tracks = Tracker().update(_found(_car(100)), DT)

    assert tracks.ids.tolist() == [0]
    assert tracks.boxes.tolist() == [_car(100)]
    assert tracks.confirmed.tolist() == [False]
    assert tracks.lost.tolist() == [False]
    assert tracks.age.tolist() == [0.0]
    assert tracks.visible().ids.tolist() == []


def test_the_second_detection_confirms_a_track() -> None:
    tracks = _seen_twice(Tracker())

    assert tracks.confirmed.tolist() == [True]
    assert tracks.visible().ids.tolist() == [0]


def test_the_detections_that_confirm_need_not_follow_each_other() -> None:
    tracker = Tracker(TrackerConfig(min_hits=3))
    tracker.update(_found(_car(100)), DT)
    tracker.update(_nothing(), DT)
    second = tracker.update(_found(_car(100)), DT)
    third = tracker.update(_found(_car(100)), DT)

    assert second.confirmed.tolist() == [False]
    assert third.confirmed.tolist() == [True]


def test_new_ids_follow_the_order_of_the_detections() -> None:
    tracks = Tracker().update(_found(_car(500), _car(100), _car(300)), DT)

    assert tracks.ids.tolist() == [0, 1, 2]
    assert tracks.boxes[:, 1].tolist() == [500, 100, 300]


def test_a_track_without_a_detection_is_lost_but_kept() -> None:
    tracker = Tracker()
    _seen_twice(tracker)

    tracks = tracker.update(_nothing(), DT)

    assert tracks.ids.tolist() == [0]
    assert tracks.lost.tolist() == [True]
    assert tracks.age.tolist() == [DT]
    assert tracks.scores.tolist() == [0.9]


def test_a_frame_without_the_detector_loses_nothing() -> None:
    tracker = Tracker()
    for frame in range(6):
        tracker.update(_found(_car(100 + 4 * frame)), DT)

    tracks = tracker.update(None, DT)

    assert tracks.lost.tolist() == [False]
    assert tracks.visible().boxes[0, 1] == pytest.approx(124, abs=1)


def test_a_track_is_matched_where_it_is_heading() -> None:
    """Half a second later it is 450 pixels further on, far from where it was seen."""
    tracker = Tracker()
    for frame in range(30):
        tracker.update(_found(_car(100 + 30 * frame)), DT)

    tracks = tracker.update(_found(_car(100 + 30 * 29 + 450)), 0.5)

    assert tracks.ids.tolist() == [0]


@pytest.mark.parametrize(
    "fps, shown, alive",
    [
        (25, 2, 25),  # 0.1 s is 2.5 frames: the shorter time wins
        (29.97, 3, 30),  # 3 frames take 0.1001 s
        (30, 3, 30),
        (59.94, 6, 60),
        (5, 0, 5),  # 0.1 s is half a frame
    ],
)
def test_times_are_counted_in_whole_frames(fps: float, shown: int, alive: int) -> None:
    tracker = Tracker()
    _seen_twice(tracker, 1 / fps)

    after = [tracker.update(_nothing(), 1 / fps) for _ in range(alive + 5)]

    assert sum(len(tracks.visible(keep_lost=0.1).ids) for tracks in after) == shown
    assert sum(len(tracks.ids) for tracks in after) == alive


def test_a_track_is_removed_only_when_the_detector_ran() -> None:
    tracker = Tracker(TrackerConfig(max_age=0.1))
    _seen_twice(tracker)
    for _ in range(20):
        unchecked = tracker.update(None, DT)

    checked = tracker.update(_nothing(), DT)

    assert unchecked.ids.tolist() == [0]
    assert checked.ids.tolist() == []


def test_a_shrinking_object_that_is_not_checked_keeps_a_box_of_one_pixel() -> None:
    tracker = Tracker()
    for frame in range(10):
        side = 80 - 7 * frame
        tracker.update(_found([100, 100, 100 + side, 100 + side]), DT)

    for _ in range(30):
        tracks = tracker.update(None, DT)

    np.testing.assert_allclose(tracks.boxes[0, 2:] - tracks.boxes[0, :2], [1.0, 1.0])
    assert np.isfinite(tracks.boxes).all()


@pytest.mark.parametrize("skip_frame", [1, 4, 9])
def test_skipped_frames_may_last_longer_than_max_age(skip_frame: int) -> None:
    tracker = Tracker(TrackerConfig(max_age=0.1))
    ids, shown = set(), []
    for frame in range(60):
        run = frame % (skip_frame + 1) == 0
        found = _found(_car(100 + 3 * frame)) if run else None
        tracks = tracker.update(found, DT)
        ids.update(tracks.ids.tolist())
        shown.append(len(tracks.visible().ids))

    assert ids == {0}
    assert shown == [0] * (skip_frame + 1) + [1] * (59 - skip_frame)


@pytest.mark.parametrize(
    "labels, scores, expected",
    [
        ([2, 2, 3], [0.9, 0.9, 0.9], 2),  # the last label does not decide
        ([2, 3], [0.5, 0.5], 2),  # a tie keeps the label
        ([2, 3, 3], [0.9, 0.5, 0.5], 3),  # outweighed
        ([2, 3, 3], [0.9, 0.4, 0.4], 2),  # more often, but with less score
    ],
)
def test_the_label_is_the_one_with_most_of_the_score(
    labels: list[int], scores: list[float], expected: int
) -> None:
    tracker = Tracker()
    for label, score in zip(labels, scores, strict=True):
        tracks = tracker.update(_found(_car(100), labels=[label], scores=[score]), DT)

    assert tracks.ids.tolist() == [0]  # another class does not stop the match
    assert tracks.labels.tolist() == [expected]
    assert tracks.scores.tolist() == [scores[-1]]


@pytest.mark.parametrize("seed", range(20))
def test_a_label_with_more_than_half_of_the_score_wins(seed: int) -> None:
    rng = np.random.RandomState(seed)
    labels = rng.choice(3, 30, p=[0.7, 0.2, 0.1])
    scores = rng.uniform(0.4, 1.0, 30)
    tracker = Tracker()
    for label, score in zip(labels, scores, strict=True):
        tracks = tracker.update(_found(_car(100), labels=[label], scores=[score]), DT)
    totals = np.bincount(labels, weights=scores, minlength=3)

    assert totals.max() > totals.sum() / 2  # the case that is promised
    assert tracks.labels.tolist() == [totals.argmax()]


@pytest.mark.parametrize(
    "box",
    [
        [400, 400, 480, np.nan],
        [400, 400, np.inf, 480],
        [-np.inf, 400, 480, 480],
        [400, 400, 480, 400],  # no width
        [480, 400, 400, 480],  # y2 above y1
    ],
)
def test_a_box_that_cannot_be_tracked_is_dropped(box: list[float]) -> None:
    tracker = Tracker()

    first = tracker.update(_found(_car(100), box), DT)
    second = tracker.update(_found(box, _car(102)), DT)

    assert first.ids.tolist() == second.ids.tolist() == [0]
    assert second.confirmed.tolist() == [True]
    assert tracker.dropped_detections == 2


@pytest.mark.parametrize("score", [np.nan, np.inf, -np.inf])
def test_a_score_that_is_not_finite_is_dropped(score: float) -> None:
    """Counted in the vote, one such score would fix the label of its track."""
    tracker = Tracker()
    bad = _found(_car(100))._replace(scores=np.array([score]))
    other = _found(_car(100))._replace(labels=np.array([5]))

    tracker.update(_found(_car(100)), DT)
    missed = tracker.update(bad, DT)
    after = [tracker.update(other, DT) for _ in range(3)]

    assert missed.lost.tolist() == [True]
    assert after[-1].labels.tolist() == [5]
    assert tracker.dropped_detections == 1


@pytest.mark.parametrize("dt", [0.0, -1.0, np.nan, np.inf])
def test_a_time_step_must_be_positive(dt: float) -> None:
    with pytest.raises(ValueError, match="dt must be a positive number"):
        Tracker().update(None, dt)


def test_the_arrays_of_a_frame_must_match() -> None:
    tracker = Tracker()
    _seen_twice(tracker)
    wrong = Detections(np.array([_car(100)]), np.zeros(0), np.array([2]))

    with pytest.raises(ValueError, match="1 boxes, 0 scores and 1 labels"):
        tracker.update(wrong, DT)

    assert tracker.update(None, DT).age.tolist() == [DT]  # the frame did not count


@pytest.mark.parametrize(
    ("shape", "count"),
    [((2, 2), 1), ((1, 1, 4), 1), ((4, 3), 3), ((4,), 1), ((0, 5), 0)],
)
def test_boxes_of_another_shape_are_refused(shape: tuple[int, ...], count: int) -> None:
    tracker = Tracker()
    _seen_twice(tracker)
    wrong = Detections(np.ones(shape), np.full(count, 0.9), np.zeros(count, int))

    with pytest.raises(ValueError, match=re.escape(f"(n, 4), got {shape}")):
        tracker.update(wrong, DT)

    assert tracker.update(None, DT).age.tolist() == [DT]  # the frame did not count


@pytest.mark.parametrize(
    "label", [1.7, -0.5, float("nan"), float("inf"), 1e300], ids=str
)
def test_a_label_that_is_not_a_whole_number_is_refused(label: float) -> None:
    """The whole frame, even if the box of that label could not be used anyway."""
    tracker = Tracker()
    _seen_twice(tracker)
    two = _found(_car(100), [100, 100, 100, 100])

    for labels in ([label, 2.0], [2.0, label]):
        with pytest.raises(
            ValueError, match=f"whole numbers, got {re.escape(str(label))}"
        ):
            tracker.update(two._replace(labels=np.array(labels)), DT)

    tracks = tracker.update(_found(_car(100), _car(400)), DT)
    assert tracks.ids.tolist() == [0, 1]
    assert tracks.age.tolist() == [0, 0]


@pytest.mark.parametrize("kind", [float, np.float32, np.uint8, np.int64, list])
def test_whole_labels_of_any_type_are_taken(kind: type) -> None:
    given = [5.0] if kind is list else np.array([5], dtype=kind)

    tracks = Tracker().update(_found(_car(100))._replace(labels=given), DT)

    assert tracks.labels.tolist() == [5]
    assert tracks.labels.dtype == int


@pytest.mark.parametrize("name", ["scores", "labels"])
@pytest.mark.parametrize("shape", [(), (2, 1), (1, 2), (2, 2), (0, 1)])
def test_scores_and_labels_of_another_shape_are_refused(
    name: str, shape: tuple[int, ...]
) -> None:
    tracker = Tracker()
    _seen_twice(tracker)
    wrong = _found(_car(300), _car(500))._replace(**{name: np.ones(shape)})
    message = re.escape(f"{name} must have shape (n,), got {shape}")

    with pytest.raises(ValueError, match=message):
        tracker.update(wrong, DT)

    after = tracker.update(_found(_car(100), _car(300)), DT)
    assert after.ids.tolist() == [0, 1]  # the refused frame used no id
    assert after.age.tolist() == [0.0, 0.0]


@pytest.mark.parametrize("boxes", [[], np.zeros((0, 4))], ids=["(0,)", "(0, 4)"])
def test_a_frame_without_boxes_loses_the_tracks(boxes: list | np.ndarray) -> None:
    tracker = Tracker()
    _seen_twice(tracker)
    empty = Detections(boxes, np.zeros(0), np.zeros(0, dtype=int))

    assert tracker.update(empty, DT).lost.tolist() == [True]


def test_changing_the_result_does_not_change_the_tracker() -> None:
    tracker = Tracker()
    tracks = _seen_twice(tracker)
    for column in (tracks.ids, tracks.scores, tracks.labels, tracks.age, tracks.boxes):
        column[:] = 7
    tracks.lost[:] = True

    after = tracker.update(None, DT)

    assert after.ids.tolist() == [0]
    assert after.scores.tolist() == [0.9]
    assert after.labels.tolist() == [2]
    assert after.age.tolist() == [DT]
    assert after.boxes.tolist() == [_car(100)]
    assert after.lost.tolist() == [False]


@pytest.mark.parametrize(
    "config, ids, x",
    [
        (TrackerConfig(), [0], 114),  # part of the way to the detection at 120
        (TrackerConfig(iou_threshold=0.9), [0, 1], 100),  # not matched at all
        (TrackerConfig(motion_noise=MotionNoise(acceleration=1e5)), [0], 120),
        (TrackerConfig(motion_noise=MotionNoise(0, 0, 0)), [0], 110),  # halfway
    ],
)
def test_the_configuration_is_used(
    config: TrackerConfig, ids: list[int], x: float
) -> None:
    tracker = Tracker(config)
    tracker.update(_found(_car(100)), DT)

    tracks = tracker.update(_found(_car(120)), DT)

    assert tracks.ids.tolist() == ids
    assert tracks.boxes[0, 1] == pytest.approx(x, abs=0.5)


def test_the_default_settings() -> None:
    motion = MotionNoise(drift=3.4, acceleration=14.0, initial_speed=30.0)

    assert TrackerConfig() == TrackerConfig(0.2, 2, 1.0, motion)
    assert Tracker().config == TrackerConfig()


def test_a_tracker_that_never_saw_anything() -> None:
    tracker = Tracker()

    for found in (None, _nothing()):
        tracks = tracker.update(found, DT)

        assert tracks.ids.shape == (0,) and tracks.boxes.shape == (0, 4)
        assert tracks.visible(keep_lost=1).ids.tolist() == []
