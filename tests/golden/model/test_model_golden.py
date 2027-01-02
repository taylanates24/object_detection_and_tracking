"""The trained model must give its recorded boxes and tracks on the CPU.

The tests are skipped unless `SORT_GOLDEN_MODEL` names the model file, and they fail
if it names a file that is missing or is not that model. Do not regenerate a golden
file to make a test pass; see `tests.golden.model.update`.
"""

import os

import pytest

from motkit.detection.detector import ModelDetector
from tests.golden.model import harness
from tests.golden.model.compare import compare
from tests.golden.model.records import PICTURES_CSV, SEQUENCE_CSV, read_record


@pytest.fixture(scope="module")
def detector() -> ModelDetector:
    path = os.environ.get(harness.MODEL_VARIABLE)
    if path is None:
        pytest.skip(f"{harness.MODEL_VARIABLE} does not name the model file")
    return harness.load_detector(path)


@pytest.mark.parametrize("name", harness.picture_names())
def test_picture_matches_golden(detector: ModelDetector, name: str) -> None:
    expected = {name: read_record(PICTURES_CSV)[name]}
    result = compare(expected, {name: harness.record_picture(detector, name)})
    print(f"{name}: {result.summary()}")
    assert not result.problems, "\n".join(result.problems)


def test_sequence_matches_golden(detector: ModelDetector) -> None:
    result = compare(read_record(SEQUENCE_CSV), harness.record_sequence(detector))
    print(f"sequence: {result.summary()}")
    assert not result.problems, "\n".join(result.problems)
