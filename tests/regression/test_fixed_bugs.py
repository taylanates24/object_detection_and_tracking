"""Bugs the first tracker had, in its own methods.

The bugs that showed through `inference.py` are checked on `tracking.Tracker` in
`test_tracker_fixed_bugs.py`.
"""

import numpy as np
import pytest

from tracker import Tracker


def test_slow_object_is_followed() -> None:
    tracker = Tracker()
    tracker.x_state = np.array([[100.0, 0.0] * 4]).T
    for frame in range(1, 60):
        tracker.prediction_and_update(np.full((4, 1), 100 + 0.6 * frame))
    assert tracker.x_state[1, 0] == pytest.approx(0.6, abs=0.1)


@pytest.mark.parametrize(
    "name, value",
    [("F", np.eye(8)), ("H", np.eye(4, 8)), ("Q_comp_mat", np.eye(2))],
    ids=["F", "H", "Q_comp_mat"],
)
def test_custom_matrix_is_used(name: str, value: np.ndarray) -> None:
    assert getattr(Tracker(**{name: value}), name) is value
