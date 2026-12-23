"""Every new object gets its own id, also when more than 30 appear together."""

from tests.golden.harness import record
from tests.golden.scenes import Detection


def _separate_objects(count: int) -> list[Detection]:
    return [
        Detection(10.0, 40.0 * i, 40.0, 40.0 * i + 30.0, 2, 0.9) for i in range(count)
    ]


def test_thirty_new_objects_all_get_ids() -> None:
    lines = record([_separate_objects(30)])
    ids = [int(line.split(",")[2]) for line in lines if line.startswith("T,")]
    assert sorted(ids) == list(range(30))


def test_thirty_one_new_objects_all_get_ids() -> None:
    lines = record([_separate_objects(31)])
    ids = [int(line.split(",")[2]) for line in lines if line.startswith("T,")]
    assert len(set(ids)) == 31
