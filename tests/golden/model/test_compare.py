"""The comparison of the model golden files finds every kind of change."""

import numpy as np
import pytest

from tests.golden.model.compare import Boxes, Record, compare, same_objects
from tests.golden.model.records import lines_of, record_of


def _boxes(*rows: tuple) -> Boxes:
    """Make `Boxes` from rows of id, label, score, y1, x1, y2, x2."""
    table = np.array(rows, dtype=float)
    ids, labels = table[:, 0].astype(int), table[:, 1].astype(int)
    return Boxes(ids, labels, table[:, 2], table[:, 3:])


CAR = (0, 2, 0.9, 100, 100, 200, 250)
BUS = (1, 4, 0.8, 100, 400, 300, 700)


def _changed(row: tuple, column: int, value: float) -> tuple:
    return (*row[:column], value, *row[column + 1 :])


def _problems(first: list[tuple], second: list[tuple]) -> list[str]:
    return compare({"a": _boxes(*first)}, {"a": _boxes(*second)}).problems


def test_same_boxes_have_no_problem() -> None:
    result = compare({"a": _boxes(CAR, BUS)}, {"a": _boxes(BUS, CAR)})

    assert result == ([], 2, 0.0, 0.0)


def test_small_differences_are_accepted_and_reported() -> None:
    other = _changed(_changed(CAR, 2, 0.9005), 3, 100.005)

    result = compare({"a": _boxes(CAR)}, {"a": _boxes(other)})

    assert result.problems == []
    assert result.box == pytest.approx(0.005)
    assert result.score == pytest.approx(0.0005)


@pytest.mark.parametrize(
    "column, value",
    [(3, 100.02), (6, 250.02), (2, 0.902), (1, 3)],
    ids=["box top", "box right", "score", "class"],
)
def test_changed_box_is_a_problem(column: int, value: float) -> None:
    assert _problems([CAR], [_changed(CAR, column, value)])


@pytest.mark.parametrize("first, second", [([CAR, BUS], [CAR]), ([CAR], [CAR, BUS])])
def test_box_in_one_only_is_a_problem(first: list, second: list) -> None:
    assert _problems(first, second)


def test_box_near_the_threshold_may_be_in_one_only() -> None:
    weak = _changed(BUS, 2, 0.4005)

    assert _problems([CAR, weak], [CAR]) == []
    assert _problems([CAR], [CAR, weak]) == []


def test_missing_frame_is_a_problem() -> None:
    assert compare({"a": _boxes(CAR)}, {}).problems


def _record(*frames: tuple[int, int]) -> Record:
    """Two tracks of one class, with the ids of each frame."""
    second = _changed(CAR, 4, 600)
    second = _changed(second, 6, 750)
    return {
        str(number): _boxes(_changed(CAR, 0, first), _changed(second, 0, other))
        for number, (first, other) in enumerate(frames)
    }


def test_ids_may_be_renamed() -> None:
    assert compare(_record((0, 1), (0, 1)), _record((5, 3), (5, 3))).problems == []


@pytest.mark.parametrize(
    "found",
    [[(0, 1), (1, 0)], [(0, 1), (0, 2)], [(0, 1), (2, 1)]],
    ids=["swapped", "second renewed", "first renewed"],
)
def test_changed_identity_is_a_problem(found: list[tuple[int, int]]) -> None:
    assert compare(_record((0, 1), (0, 1)), _record(*found)).problems


def test_two_tracks_may_not_become_one_id() -> None:
    assert compare(_record((0, 1)), _record((7, 7))).problems


def test_record_survives_its_lines() -> None:
    record = {"a.jpg": _boxes(CAR, BUS), "b.jpg": _boxes(BUS)}

    result = compare(record, record_of(lines_of(record)))

    assert result == ([], 3, 0.0, 0.0)


def test_same_objects_allows_other_numbers_but_not_another_class() -> None:
    moved = _changed(_changed(CAR, 2, 0.6), 4, 110)
    renamed = _changed(BUS, 1, 3)

    assert same_objects({"a": _boxes(CAR, BUS)}, {"a": _boxes(moved, renamed)}) == (
        1,
        2,
    )


def test_same_objects_counts_the_side_with_more_boxes() -> None:
    far = _changed(_changed(CAR, 4, 900), 6, 1050)

    assert same_objects({"a": _boxes(CAR)}, {"a": _boxes(CAR, far)}) == (1, 2)
    assert same_objects({"a": _boxes(CAR)}, {"b": _boxes(CAR)}) == (0, 2)
