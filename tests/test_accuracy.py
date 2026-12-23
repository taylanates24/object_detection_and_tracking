"""The synthetic scenes and the accuracy measured on them."""

import numpy as np
import pytest

from evaluation.replay import Session, replay
from evaluation.runner import load_settings, prepare
from evaluation.scenes import (
    SCENES,
    Noise,
    Scene,
    Trajectory,
    detections,
    input_digest,
    truth,
)
from tests.golden.harness import import_inference

SETTINGS = {"max_age": 3, "min_hits": 1, "skip_frame": 0, "iou_thr": 0.3}
NOTHING = (np.zeros((0, 4)), np.zeros(0, dtype=int), np.zeros(0))


def _car(x: float) -> tuple:
    """The detections of a frame with one object."""
    box = np.array([[100.0, x, 180.0, x + 80.0]])
    return box, np.array([2]), np.array([0.9])


@pytest.mark.parametrize("name", sorted(SCENES))
def test_a_scene_is_the_same_every_time(name: str) -> None:
    scene = SCENES[name]
    first, second = truth(scene), truth(scene)
    assert input_digest(first, detections(scene, first)) == input_digest(
        second, detections(scene, second)
    )


def test_scene_boxes_are_rounded_to_four_decimals() -> None:
    scene = SCENES["missed"]
    true = truth(scene)
    for frame in (*true, *detections(scene, true)):
        assert np.array_equal(frame.boxes, frame.boxes.round(4))


def test_the_input_digest_sees_a_change_in_the_last_decimal() -> None:
    scene = SCENES["crossing"]
    true = truth(scene)
    found = detections(scene, true)
    before = input_digest(true, found)
    found[10].boxes[0, 0] += 0.0001
    assert input_digest(true, found) != before


def test_the_bad_boxes_reach_the_tracker_input() -> None:
    scene = SCENES["invalid_box"]
    found = detections(scene, truth(scene))
    bad = [n for n, frame in enumerate(found) if not np.isfinite(frame.boxes).all()]
    assert bad == [20, 40]


def test_the_runner_reports_what_is_drawn() -> None:
    session = Session(import_inference(), {**SETTINGS, "min_hits": 2})
    for number in (0, 1):  # not matched often enough yet
        ids, boxes = session.step(number, _car(100))
        assert (ids.tolist(), boxes.shape) == ([], (0, 4))
    ids, boxes = session.step(2, _car(100))
    assert ids.tolist() == [0]
    assert boxes[0] == pytest.approx([100, 100, 180, 180], abs=1)


def test_the_predicted_box_of_a_lost_object_is_reported_until_max_age() -> None:
    frames = [_car(100)] * 2 + [NOTHING] * 4  # max_age is 3
    reported, error = replay(import_inference(), frames, SETTINGS)
    assert [ids.tolist() for ids, _ in reported] == [[], [0], [0], [0], [0], []]
    assert error is None


def test_after_a_crash_nothing_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    inference = import_inference()
    process_frame = inference.process_frame

    def fail_in_frame_2(image: None, detector: object, number: int, *args) -> None:
        if number == 2:
            raise ValueError("boom")
        process_frame(image, detector, number, *args)

    monkeypatch.setattr(inference, "process_frame", fail_in_frame_2)
    reported, error = replay(inference, [_car(100)] * 5, SETTINGS)
    # a new track is drawn from its second frame on
    assert [len(ids) for ids, _ in reported] == [0, 1, 0, 0, 0]
    assert error == "ValueError in frame 2"


def test_detections_at_or_below_the_score_threshold_are_dropped() -> None:
    def one_object(rng: np.random.RandomState) -> list[Trajectory]:
        return [Trajectory(0, 0, 100, 100, 0, 0, 80, 80)]

    for score, kept in ((0.4, 0), (0.4001, 1)):  # as `detector.py`: score > thr
        scene = Scene(1, 1, one_object, Noise(score=score, score_spread=0))
        assert len(prepare(scene, 0.4).inputs[0][0]) == kept


def test_the_settings_are_those_of_inference_yaml() -> None:
    assert load_settings() == {**SETTINGS, "score_thr": 0.4}
