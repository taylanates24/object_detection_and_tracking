"""A limit for tests of processes: a mistake there makes them wait for ever."""

import signal
from collections.abc import Iterator

import pytest

SECONDS = 20


@pytest.fixture
def limited_time() -> Iterator[None]:
    """Fail the test if it is not done after `SECONDS`.

    What it closes on its way out may wait for ever too, so the limit comes again after
    every further second.
    """

    def stop(*_: object) -> None:
        raise TimeoutError(f"the test was not done after {SECONDS} seconds")

    before = signal.signal(signal.SIGALRM, stop)
    signal.setitimer(signal.ITIMER_REAL, SECONDS, 1)
    yield
    signal.setitimer(signal.ITIMER_REAL, 0)
    signal.signal(signal.SIGALRM, before)
