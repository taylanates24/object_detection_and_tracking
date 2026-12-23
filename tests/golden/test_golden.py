"""The whole tracking step must reproduce the recorded tracks and drawing calls exactly.

Do not regenerate a golden file to make a test pass; see `tests.golden.update`.
"""

import pytest

from tests.golden import harness
from tests.golden.scenes import SCENES


@pytest.mark.parametrize("name", sorted(SCENES))
def test_committed_input_matches_scene(name: str) -> None:
    assert harness.read_lines(harness.input_path(name)) == harness.input_lines(
        SCENES[name]
    )


@pytest.mark.parametrize("name", sorted(SCENES))
def test_behaviour_matches_golden(name: str) -> None:
    assert harness.record_scene(name) == harness.read_lines(harness.golden_path(name))
