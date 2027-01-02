"""Overlap and one to one matching of `motkit.tracking.matching`."""

import numpy as np
import pytest

from motkit.tracking.matching import iou, match


def _boxes(*boxes: list[float]) -> np.ndarray:
    return np.array(boxes, dtype=float).reshape(-1, 4)


@pytest.mark.parametrize(
    "other, expected",
    [
        ([0, 0, 10, 10], 1.0),
        ([0, 0, 10, 5], 0.5),
        ([5, 5, 15, 15], 25 / 175),
        ([0, 10, 10, 20], 0.0),  # touching
        ([20, 20, 30, 30], 0.0),
        ([20, 0, 30, 10], 0.0),  # apart in y only
    ],
)
def test_iou_of_two_boxes(other: list[float], expected: float) -> None:
    overlap = iou(_boxes([0, 0, 10, 10]), _boxes(other))

    assert overlap.tolist() == [[pytest.approx(expected)]]


def test_iou_has_a_row_per_first_box_and_a_column_per_second_box() -> None:
    first = _boxes([0, 0, 10, 10], [100, 100, 110, 130])
    second = _boxes([100, 100, 110, 130], [50, 50, 60, 60], [0, 0, 10, 10])

    assert iou(first, second).tolist() == [[0, 0, 1], [1, 0, 0]]


def test_two_boxes_without_area_have_no_overlap() -> None:
    assert iou(_boxes([5, 5, 5, 5]), _boxes([5, 5, 5, 5])).tolist() == [[0.0]]


def test_the_total_overlap_decides() -> None:
    """The best pair of the first track would leave the second one without a box."""
    tracks = _boxes([0, 0, 10, 10], [0, 4, 10, 14])
    detections = _boxes([0, 1, 10, 11], [0, -3, 10, 7])

    rows, columns = match(tracks, detections, 0.2)

    assert dict(zip(rows.tolist(), columns.tolist(), strict=True)) == {0: 1, 1: 0}


def test_a_pair_under_the_threshold_is_not_matched() -> None:
    tracks = _boxes([0, 0, 10, 10], [50, 50, 60, 60])
    detections = _boxes([50, 50, 60, 60], [0, 9, 10, 19])

    rows, columns = match(tracks, detections, 0.2)

    assert (rows.tolist(), columns.tolist()) == ([1], [0])


def test_a_pair_at_the_threshold_is_matched() -> None:
    rows, columns = match(_boxes([0, 0, 10, 10]), _boxes([0, 0, 10, 5]), 0.5)

    assert (rows.tolist(), columns.tolist()) == ([0], [0])


@pytest.mark.parametrize("tracks, detections", [(0, 0), (0, 3), (3, 0)])
def test_nothing_to_match(tracks: int, detections: int) -> None:
    rows, columns = match(
        np.ones((tracks, 4)) * [0, 0, 1, 1],
        np.ones((detections, 4)) * [0, 0, 1, 1],
        0.2,
    )

    assert rows.tolist() == [] and columns.tolist() == []
