"""The C++ assignment picks the pairs that SciPy picks for the Python tracker."""

import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

from tests.cpp.tools import run_tool


def _pairs(values: np.ndarray) -> list[list[int]]:
    written = run_tool("assign", *values.shape, data=values.astype(float).tobytes())
    return [[int(word) for word in line.split()] for line in written.splitlines()]


def _expected(values: np.ndarray) -> list[list[int]]:
    return np.stack(linear_sum_assignment(values, maximize=True), axis=1).tolist()


@pytest.mark.parametrize(
    "shape", [(1, 1), (6, 6), (4, 9), (9, 4), (1, 7), (7, 1), (80, 80), (170, 150)]
)
def test_the_total_is_the_largest(shape: tuple[int, int]) -> None:
    for seed in range(3):
        values = np.random.default_rng(seed).random(shape)

        assert _pairs(values) == _expected(values)


@pytest.mark.parametrize("seed", range(40))
def test_a_tie_is_decided_as_scipy_does(seed: int) -> None:
    """Few different values, so that many assignments have the largest total."""
    rng = np.random.default_rng(seed)
    values = rng.integers(0, 4, rng.integers(1, 12, 2)) / 4

    assert _pairs(values) == _expected(values)


@pytest.mark.parametrize("shape", [(0, 0), (0, 3), (3, 0)])
def test_without_rows_or_columns_there_is_no_pair(shape: tuple[int, int]) -> None:
    assert _pairs(np.zeros(shape)) == []
