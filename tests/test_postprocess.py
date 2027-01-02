"""`motkit/detection/postprocess.py`: from the outputs of a model to detections."""

import numpy as np
import pytest

from motkit.detection.postprocess import Selection, nms, postprocess
from motkit.detection.preprocess import Scale

SAME_SIZE = Scale(1, 1)


def _boxes(*rows: tuple[float, ...]) -> np.ndarray:
    return np.array(rows, dtype=np.float32).reshape(-1, 4)


def _scores(*rows: tuple[float, ...]) -> np.ndarray:
    return np.array(rows, dtype=np.float32)


def test_a_box_is_one_detection_of_its_best_class() -> None:
    found = postprocess(
        _boxes((0, 0, 10, 10)),
        _scores((0.7, 0.9)),
        SAME_SIZE,
        Selection(0.4, 0.65),
    )

    assert found.labels.tolist() == [1]
    assert found.scores.tolist() == pytest.approx([0.9])


def test_boxes_go_back_to_the_image_as_y_x_with_the_scale_of_each_side() -> None:
    found = postprocess(
        _boxes((20, 30, 40, 90)),
        _scores((0.9,)),
        Scale(x=2, y=3),
        Selection(0.4, None),
    )

    assert found.boxes.tolist() == [[10, 10, 30, 20]]  # y1, x1, y2, x2


def test_only_scores_above_the_threshold_are_detections() -> None:
    boxes = _boxes((0, 0, 1, 1), (5, 5, 6, 6), (8, 8, 9, 9))

    scores = _scores((0.5,), (0.51,), (0.1,))

    found = postprocess(boxes, scores, SAME_SIZE, Selection(0.5, None))

    assert found.scores.tolist() == pytest.approx([0.51])


def test_scores_and_labels_stay_with_their_boxes() -> None:
    boxes = _boxes((0, 0, 5, 5), (1, 2, 3, 4))

    found = postprocess(
        boxes, _scores((0.25, 0), (0, 0.75)), SAME_SIZE, Selection(0.4, None)
    )

    assert found.boxes.tolist() == [[2, 1, 4, 3]]
    assert found.scores.tolist() == [0.75]
    assert found.labels.tolist() == [1]


def test_a_threshold_of_zero_keeps_a_box_with_a_low_score() -> None:
    found = postprocess(
        _boxes((0, 0, 5, 5)), _scores((0.25,)), SAME_SIZE, Selection(0, None)
    )

    assert len(found.boxes) == len(found.scores) == 1


def test_suppression_is_within_a_class_only() -> None:
    boxes = _boxes((0, 0, 10, 10), (0, 0, 10, 9), (0, 0, 10, 10))
    scores = _scores((0.8, 0), (0.9, 0), (0, 0.7))

    found = postprocess(boxes, scores, SAME_SIZE, Selection(0.4, 0.65))

    assert found.labels.tolist() == [0, 1]
    assert found.scores.tolist() == pytest.approx([0.9, 0.7])


def test_without_suppression_every_box_stays_by_class_and_score() -> None:
    boxes = _boxes((0, 0, 10, 10), (0, 0, 10, 10), (0, 0, 10, 10))
    scores = _scores((0, 0.9), (0.5, 0), (0.8, 0))

    found = postprocess(boxes, scores, SAME_SIZE, Selection(0.4, None))

    assert found.labels.tolist() == [0, 0, 1]
    assert found.scores.tolist() == pytest.approx([0.8, 0.5, 0.9])


def test_suppression_keeps_boxes_that_overlap_no_more_than_the_limit() -> None:
    # the second box has an IoU of exactly 0.5 with the first, the third 0.6
    boxes = _boxes((0, 0, 10, 10), (0, 0, 10, 5), (0, 0, 10, 6))

    kept = nms(boxes, _scores(0.9, 0.8, 0.7), 0.5)

    assert kept.tolist() == [0, 1]


def test_no_box_above_the_threshold_gives_empty_detections() -> None:
    boxes, scores = _boxes((0, 0, 1, 1)), _scores((0.1, 0.2))

    found = postprocess(boxes, scores, SAME_SIZE, Selection(0.4, 0.5))

    assert found.boxes.shape == (0, 4)
    assert found.scores.shape == (0,)
    assert found.labels.shape == (0,)
    assert found.labels.dtype.kind == "i"


def test_a_score_that_is_not_a_number_is_passed_on_to_be_counted() -> None:
    boxes = _boxes((0, 0, 1, 1), (5, 5, 6, 6))

    found = postprocess(
        boxes, _scores((np.nan,), (0.9,)), SAME_SIZE, Selection(0.4, 0.65)
    )

    assert len(found.scores) == 2
    assert np.isnan(found.scores).sum() == 1


def test_with_several_classes_a_box_is_a_detection_of_each_above_the_threshold() -> (
    None
):
    boxes = _boxes((0, 0, 10, 10), (20, 20, 30, 30), (40, 40, 50, 50))
    scores = _scores((0.7, 0.9), (0.5, 0.1), (0.2, 0.3))

    found = postprocess(boxes, scores, SAME_SIZE, Selection(0.4, None, True))

    assert found.labels.tolist() == [0, 0, 1]
    assert found.scores.tolist() == pytest.approx([0.7, 0.5, 0.9])
    assert found.boxes[:, 0].tolist() == [0, 20, 0]  # the first box twice


def test_with_several_classes_there_are_at_most_as_many_as_boxes() -> None:
    boxes = _boxes((0, 0, 10, 10), (20, 20, 30, 30))

    found = postprocess(
        boxes, _scores((0.7, 0.9), (0.8, 0.6)), SAME_SIZE, Selection(0.4, None, True)
    )

    # the two best of the four scores: one of each box
    assert found.labels.tolist() == [0, 1]
    assert found.scores.tolist() == pytest.approx([0.8, 0.9])


def test_with_several_classes_suppression_is_still_within_a_class() -> None:
    boxes = _boxes((0, 0, 10, 10), (0, 0, 10, 9), (20, 20, 30, 30), (40, 40, 50, 50))
    scores = _scores((0.8, 0.6), (0.9, 0), (0, 0.7), (0, 0))

    found = postprocess(boxes, scores, SAME_SIZE, Selection(0.4, 0.65, True))

    assert found.labels.tolist() == [0, 1, 1]
    assert found.scores.tolist() == pytest.approx([0.9, 0.7, 0.6])


def test_with_several_classes_a_score_that_is_not_a_number_is_not_cut_off() -> None:
    boxes = _boxes((0, 0, 1, 1), (5, 5, 6, 6))
    scores = _scores((0.9, 0.8), (np.nan, 0.7))

    found = postprocess(boxes, scores, SAME_SIZE, Selection(0.4, None, True))

    assert len(found.scores) == 2
    assert np.isnan(found.scores).sum() == 1
