"""The ID pool holds 30 ids, so more than 30 new objects in one frame crash the tracker.

This pins the current behaviour. The fix will turn the second test around.
"""
from typing import List

import pytest

from tests.golden.harness import record
from tests.golden.scenes import Detection


def _separate_objects(count: int) -> List[Detection]:
    return [Detection(10.0, 40.0 * i, 40.0, 40.0 * i + 30.0, 2, 0.9) for i in range(count)]


def test_thirty_new_objects_all_get_ids() -> None:
    lines = record([_separate_objects(30)])
    ids = [int(line.split(",")[2]) for line in lines if line.startswith("T,")]
    assert sorted(ids) == list(range(30))


def test_thirty_one_new_objects_crash() -> None:
    with pytest.raises(IndexError):
        record([_separate_objects(31)])
