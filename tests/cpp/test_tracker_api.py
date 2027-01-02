"""The public C++ tracker (`cpp/tracker`) shows what the Python tracker shows.

Its boxes are x1, y1, x2, y2 and those of the Python tracker y1, x1, y2, x2, so the
tests turn them round on the way.
"""

import subprocess
from typing import NamedTuple

import numpy as np
import pytest

from motkit.config import KEEP_LOST
from motkit.tracking import Detections, Tracker, TrackerConfig, Tracks
from tests.cpp.tools import tool
from tests.golden import harness
from tests.golden.scenes import SCENES
from tests.test_tracking_properties import _traffic

Video = list[Detections | None]
NOTHING = Detections(np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int))


class Shown(NamedTuple):
    """The tracks that the library returns for a frame."""

    ids: np.ndarray
    boxes: np.ndarray  # x1, y1, x2, y2
    labels: np.ndarray
    scores: np.ndarray
    lost: np.ndarray


def _turned(boxes: np.ndarray) -> np.ndarray:
    return boxes[:, [1, 0, 3, 2]]


def _lines(found: Detections | None, dt: float | None) -> str:
    """Write a frame for `track_api`; `found` has boxes as Python keeps them."""
    time = "-" if dt is None else repr(float(dt))
    if found is None:
        return f"{time} -1\n"
    lines = [f"{time} {len(found.boxes)}"]
    for box, score, label in zip(_turned(found.boxes), *found[1:], strict=True):
        sides = " ".join(repr(float(side)) for side in box)
        lines.append(f"{sides} {int(label)} {float(score)!r}")
    return "\n".join(lines) + "\n"


def _options(config: TrackerConfig, keep_lost: float) -> tuple[float, ...]:
    return config.iou_threshold, config.min_hits, config.max_age, keep_lost


class ApiTracker:
    """A `motkit::Tracker` in a process of its own, which gets one frame at a time.

    Without `options` it has those that the library sets itself.
    """

    def __init__(self, fps: float, options: tuple[float, ...] = ()) -> None:
        self.dropped_detections = 0
        self._process = subprocess.Popen(
            [tool("track_api"), *(repr(value) for value in (fps, *options))],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    def __enter__(self) -> "ApiTracker":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> tuple[int, str]:
        """End the process; return its exit code and what it said."""
        said = self._process.communicate()[1]
        return self._process.returncode, said

    def advance(self, found: Detections | None, dt: float | None = None) -> Shown:
        """Call `update`, or `skip` if the detector did not run."""
        assert self._process.stdin and self._process.stdout
        self._process.stdin.write(_lines(found, dt))
        self._process.stdin.flush()
        first = self._process.stdout.readline().split()
        assert first, "the C++ tracker ended"
        count, self.dropped_detections = (int(word) for word in first)
        rows = [self._process.stdout.readline().split() for _ in range(count)]
        table = np.array(rows, dtype=object).reshape(count, 8)
        return Shown(
            ids=table[:, 0].astype(int),
            boxes=table[:, 1:5].astype(float),
            labels=table[:, 5].astype(int),
            scores=table[:, 6].astype(float),
            lost=table[:, 7].astype(int).astype(bool),
        )


class _ForTheHarness:
    """The library with the interface of `tracking.Tracker`, for the golden scenes.

    It only has the shown tracks, and the frames take their usual time.
    """

    def __init__(self, config: TrackerConfig) -> None:
        self.api = ApiTracker(harness.FPS, _options(config, harness.KEEP_LOST))

    def update(self, found: Detections | None, dt: float) -> Tracks:
        assert dt == 1 / harness.FPS
        shown = self.api.advance(found)
        count = len(shown.ids)
        return Tracks(
            ids=shown.ids,
            boxes=_turned(shown.boxes),
            scores=shown.scores,
            labels=shown.labels,
            confirmed=np.ones(count, dtype=bool),
            lost=shown.lost,
            age=np.zeros(count),
            dt=dt,
        )


def _shown_lines(lines: list[str]) -> list[str]:
    return [line for line in lines if line.startswith("D,")]


@pytest.mark.parametrize("name", sorted(SCENES))
def test_a_golden_scene_shows_the_recorded_boxes(name: str) -> None:
    trackers: list[_ForTheHarness] = []

    def start(config: TrackerConfig) -> _ForTheHarness:
        trackers.append(_ForTheHarness(config))
        return trackers[0]

    lines = harness.record_scene(name, start)

    assert trackers[0].api.close() == (0, "")
    recorded = harness.read_lines(harness.tracks_path(name))
    assert _shown_lines(lines) == _shown_lines(recorded)


def _assert_same(
    video: Video,
    api: ApiTracker,
    python: Tracker,
    times: list[float] | None = None,
    usual: float = 1 / 30,
) -> int:
    """Give both the video; return how many lost tracks were shown.

    Without `times` the library gets none, and a frame takes `usual` seconds.
    """
    lost = 0
    for found, dt in zip(video, times or [None] * len(video), strict=True):
        tracks = python.update(found, usual if dt is None else dt)
        expected = tracks.visible(KEEP_LOST)
        shown = api.advance(found, dt)
        np.testing.assert_array_equal(shown.ids, expected.ids)
        np.testing.assert_array_equal(shown.boxes, _turned(expected.boxes))
        np.testing.assert_array_equal(shown.labels, expected.labels)
        np.testing.assert_array_equal(shown.scores, expected.scores)
        np.testing.assert_array_equal(shown.lost, expected.lost)
        assert api.dropped_detections == python.dropped_detections
        lost += int(shown.lost.sum())
    return lost


def test_the_options_of_the_library_are_those_of_python() -> None:
    video: Video = list(_traffic(0, frames=240))
    video[7::11] = [None] * len(video[7::11])

    with ApiTracker(30) as api:
        lost = _assert_same(video, api, Tracker())

    assert lost > 0  # or `keep_lost` would not be tested


@pytest.mark.parametrize("seed", range(8))
def test_random_traffic_gives_the_same_bits(seed: int) -> None:
    """With other limits, frame rates, frames without the detector and, for the odd
    seeds, frames that are not evenly spaced."""
    video: Video = list(_traffic(seed, frames=120))
    video[3 :: 5 + seed] = [None] * len(video[3 :: 5 + seed])
    config = TrackerConfig(
        iou_threshold=[0.2, 0.3, 0.5][seed % 3],
        min_hits=1 + seed % 4,
        max_age=[1.0, 0.1, 0.0][seed % 3],
    )
    fps = [30, 45, 30000 / 1001, 60][seed % 4]
    uneven = np.random.RandomState(seed).uniform(0.5, 3, len(video)) / fps
    times = [float(dt) for dt in uneven] if seed % 2 else None

    with ApiTracker(fps, _options(config, KEEP_LOST)) as api:
        _assert_same(video, api, Tracker(config), times, 1 / fps)


def test_what_cannot_be_used_is_dropped_and_counted() -> None:
    box = [10.0, 10.0, 50.0, 60.0]
    unusable = np.array(
        [
            box,
            [np.nan, 10, 50, 60],
            [10, 10, np.inf, 60],
            [10, 10, 10, 60],  # no height
            [10, 60, 50, 10],  # turned inside out
            box,
            [200, 200, 220, 230],
        ]
    )
    scores = np.array([0.9, 0.9, 0.9, 0.9, 0.9, np.nan, 0.5])
    found = Detections(unusable, scores, np.arange(7))

    with ApiTracker(25) as api:
        _assert_same([found, found, None, found], api, Tracker(), usual=1 / 25)

    assert api.dropped_detections == 15


@pytest.mark.parametrize(
    ("fps", "options", "named"),
    [
        (0.0, (), "fps"),
        (-30.0, (), "fps"),
        (float("nan"), (), "fps"),
        (float("inf"), (), "fps"),
        (30, (0.0, 2, 1.0, 0.1), "iou_threshold"),
        (30, (1.5, 2, 1.0, 0.1), "iou_threshold"),
        (30, (float("nan"), 2, 1.0, 0.1), "iou_threshold"),
        (30, (0.2, 0, 1.0, 0.1), "min_hits"),
        (30, (0.2, 2, -1.0, 0.1), "max_age"),
        (30, (0.2, 2, float("inf"), 0.1), "max_age"),
        (30, (0.2, 2, 1.0, -0.1), "keep_lost"),
        (30, (0.2, 2, 1.0, float("nan")), "keep_lost"),
    ],
)
def test_a_value_that_makes_no_sense_is_refused(
    fps: float, options: tuple[float, ...], named: str
) -> None:
    code, said = ApiTracker(fps, options).close()

    assert code == 1
    assert f"{named} must be" in said


@pytest.mark.parametrize("found", [NOTHING, None], ids=["update", "skip"])
@pytest.mark.parametrize("dt", [0.0, -0.1, float("nan"), float("inf")])
def test_a_time_that_does_not_move_on_is_refused(
    found: Detections | None, dt: float
) -> None:
    api = ApiTracker(30)

    with pytest.raises(AssertionError, match="ended"):
        api.advance(found, dt)

    code, said = api.close()
    assert code == 1
    assert "dt must be a positive number of seconds" in said
