"""Known bugs of the tracker, written as the behaviour it should have.

Each test is a strict expected failure. The change that fixes a bug removes the
mark first, so that the test is seen failing before the fix.
"""

from typing import List

import numpy as np
import pytest

from tests.golden.harness import record
from tests.golden.scenes import Detection
from tracker import Tracker

NAN = float("nan")
INF = float("inf")


def _known_bug(reason: str, raises: type = AssertionError) -> pytest.MarkDecorator:
    return pytest.mark.xfail(strict=True, raises=raises, reason=reason)


def _car(x: float, y: float = 100.0) -> Detection:
    return Detection(y, x, y + 80, x + 80, 2, 0.9)


def _tracks(lines: List[str], frame: int) -> List[List[str]]:
    """Return the fields of every track line of a frame."""
    return [line.split(",") for line in lines if line.startswith(f"T,{frame},")]


def _updated(lines: List[str], frame: int) -> List[List[str]]:
    """Return the tracks that were created or matched in a frame (no_losses is 0)."""
    return [fields for fields in _tracks(lines, frame) if fields[8] == "0"]


@_known_bug("dead tracks are never removed from the list")
def test_dead_track_is_removed() -> None:
    lines = record([[_car(100)]] + [[]] * 6)
    assert _tracks(lines, 6) == []


@_known_bug("dead tracks return their id on every frame, so ids repeat")
def test_live_tracks_have_distinct_ids() -> None:
    newcomers = [_car(100 + 150 * i, 400) for i in range(5)]
    lines = record([[_car(100)]] + [[]] * 89 + [newcomers])
    ids = [fields[2] for fields in _updated(lines, 90)]
    assert len(ids) == 5
    assert len(set(ids)) == 5


@_known_bug("max_age does not limit which tracks can be matched")
def test_track_older_than_max_age_is_not_revived() -> None:
    lines = record([[_car(100)]] + [[]] * 20 + [[_car(100)]])
    hits = [fields[7] for fields in _updated(lines, 21)]
    assert hits == ["0"]  # a new track, not the old one matched again


@_known_bug("the state is truncated to int after every step")
def test_slow_object_is_followed() -> None:
    tracker = Tracker()
    tracker.x_state = np.array([[100.0, 0.0] * 4]).T
    for frame in range(1, 60):
        tracker.prediction_and_update(np.full((4, 1), 100 + 0.6 * frame))
    assert tracker.x_state[1, 0] == pytest.approx(0.6, abs=0.1)


@_known_bug("matrices passed to the tracker are ignored", raises=AttributeError)
@pytest.mark.parametrize(
    "name, value",
    [("F", np.eye(8)), ("H", np.eye(4, 8)), ("Q_comp_mat", np.eye(2))],
    ids=["F", "H", "Q_comp_mat"],
)
def test_custom_matrix_is_used(name: str, value: np.ndarray) -> None:
    assert getattr(Tracker(**{name: value}), name) is value


@_known_bug("one box without area clears the IoU of every other pair")
def test_degenerate_box_does_not_cost_the_others_their_id() -> None:
    broken = Detection(400.0, 400.0, 480.0, 399.0, 2, 0.9)  # x2 = x1 - 1
    lines = record([[_car(100), broken]] * 3)
    ids = [
        fields[2]
        for frame in range(3)
        for fields in _updated(lines, frame)
        if fields[4] == "100"  # the x1 of the healthy car
    ]
    assert ids == ["0", "0", "0"]


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(NAN, marks=_known_bug("a NaN box stops the tracker", ValueError)),
        pytest.param(INF, marks=_known_bug("an infinite box becomes a track")),
    ],
    ids=["nan", "inf"],
)
def test_box_that_is_not_finite_is_skipped(value: float) -> None:
    broken = Detection(400.0, 400.0, 480.0, value, 2, 0.9)
    lines = record([[_car(100), broken], [_car(102), broken], [_car(104)]])
    for frame in range(3):
        assert [fields[2] for fields in _tracks(lines, frame)] == ["0"]
