"""The synthetic scenes and the accuracy measured on them."""

import numpy as np
import pytest

from evaluation.scenes import SCENES, detections, input_digest, truth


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
