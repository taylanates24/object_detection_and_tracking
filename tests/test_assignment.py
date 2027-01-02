"""`motkit/tracking/assignment.py` picks the pairs that SciPy picks."""

from collections.abc import Callable

import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

from motkit.tracking import Detections, Tracker, matching
from motkit.tracking.assignment import best_assignment
from motkit.tracking.matching import iou

# seed, steps between 0 and 1, and shape of matrices on which rounding matters
LIFTED = [
    (2979, 3, (5, 5)),
    (2918, 5, (7, 7)),
    (1080, 7, (9, 8)),
    (14809, 5, (12, 12)),
    (5977, 7, (12, 5)),
    (9768, 3, (10, 11)),
]


def _scipy(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rows, columns = linear_sum_assignment(values, maximize=True)
    return rows, columns


def _assert_the_pairs_of_scipy(values: np.ndarray) -> None:
    for ours, expected in zip(best_assignment(values), _scipy(values), strict=True):
        np.testing.assert_array_equal(ours, expected)


@pytest.mark.parametrize(
    "shape", [(1, 1), (6, 6), (4, 9), (9, 4), (1, 7), (7, 1), (80, 80), (170, 150)]
)
def test_the_total_is_the_largest(shape: tuple[int, int]) -> None:
    for seed in range(3):
        _assert_the_pairs_of_scipy(np.random.default_rng(seed).random(shape))


@pytest.mark.parametrize("seed", range(20))
def test_a_tie_is_decided_as_scipy_does(seed: int) -> None:
    """Few different values, so that many assignments have the largest total.

    Every second matrix is mostly zeros, as the overlaps of boxes are.
    """
    rng = np.random.default_rng(seed)
    for number in range(60):
        steps = rng.integers(1, 6)
        values = rng.integers(0, steps + 1, rng.integers(1, 14, 2)) / steps
        if number % 2:
            values *= rng.random(values.shape) < 0.3
        _assert_the_pairs_of_scipy(values)


def test_a_price_that_rounding_lifts_above_zero_is_seen() -> None:
    """Thirds, fifths and sevenths are not exact, so equal totals differ a little.

    About one such matrix in 5000 shows it, so the matrices were searched for.
    """
    for seed, steps, shape in LIFTED:
        rng = np.random.default_rng(seed)
        _assert_the_pairs_of_scipy(rng.integers(0, steps + 1, shape) / steps)


@pytest.mark.parametrize("shape", [(100, 100), (60, 100), (100, 60)])
def test_a_tie_in_a_large_matrix(shape: tuple[int, int]) -> None:
    rng = np.random.default_rng(0)
    _assert_the_pairs_of_scipy(rng.integers(0, 4, shape) / 4)
    _assert_the_pairs_of_scipy(np.zeros(shape))
    rows = rng.random((10, shape[1]))
    _assert_the_pairs_of_scipy(rows[rng.integers(0, 10, shape[0])])  # equal rows


@pytest.mark.parametrize("shape", [(0, 0), (0, 3), (3, 0)])
def test_without_rows_or_columns_there_is_no_pair(shape: tuple[int, int]) -> None:
    rows, columns = best_assignment(np.zeros(shape))

    assert rows.shape == columns.shape == (0,)
    assert rows.dtype == columns.dtype == int


def _crowd(seed: int, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Boxes packed into a small area, and the same ones moved a little, mixed up."""
    rng = np.random.default_rng(seed)
    corner = rng.uniform(0, 300, (count, 2))
    boxes = np.hstack([corner, corner + rng.uniform(40, 120, (count, 2))])
    return boxes, rng.permutation(boxes + rng.normal(0, 8, boxes.shape))


@pytest.mark.parametrize("seed", range(5))
def test_the_overlaps_of_a_crowd(seed: int) -> None:
    boxes, moved = _crowd(seed, 100)

    _assert_the_pairs_of_scipy(iou(boxes, moved))
    _assert_the_pairs_of_scipy(iou(boxes, moved[:60]))
    _assert_the_pairs_of_scipy(iou(boxes[:60], moved))


def _follow(assign: Callable, monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    """Follow a crowd in which every fifth box is found twice."""
    monkeypatch.setattr(matching, "best_assignment", assign)
    rng = np.random.default_rng(1)
    boxes, _ = _crowd(1, 80)
    speed = np.tile(rng.normal(0, 3, (80, 2)), 2)
    tracker, output = Tracker(), []
    for frame in range(40):
        seen = (boxes + frame * speed)[rng.random(80) < 0.9]
        seen = np.concatenate([seen, seen[::5]])
        found = Detections(seen, rng.uniform(0.4, 1, len(seen)), np.zeros(len(seen)))
        output.append(tuple(tracker.update(found, 1 / 30)))
    return output


def test_a_tracker_in_a_crowd_gives_the_same_bits_as_with_scipy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ours = _follow(best_assignment, monkeypatch)
    expected = _follow(_scipy, monkeypatch)

    assert len(ours[-1][0]) > 80
    for frame, other in zip(ours, expected, strict=True):
        for column, same in zip(frame, other, strict=True):
            np.testing.assert_array_equal(column, same)
