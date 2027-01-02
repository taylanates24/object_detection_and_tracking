"""The C++ drawing against `motkit/drawing.py`: the same pictures, pixel by pixel."""

import numpy as np
import pytest

from motkit.drawing import draw_tracks
from motkit.tracking import Tracks
from tests.cpp.tools import run_tool

CLASSES = ("pedestrian", "rider", "car", "truck", "traffic sign")
SIZE = (240, 320)  # height, width


def _tracks(seed: int) -> Tracks:
    """Boxes inside and over the edges, many of them on half pixels."""
    values = np.random.default_rng(seed)
    count = 12
    corners = values.integers(-80, 640, (count, 2)) / 2
    sides = values.integers(1, 240, (count, 2)) / 2
    boxes = np.concatenate((corners, corners + sides), axis=1)
    boxes[::3] += values.random((len(boxes[::3]), 4))
    ids = values.integers(0, 100_000, count)
    scores = np.round(values.random(count), 3)
    scores[0], scores[1], scores[2] = 0.005, 0.125, 1.0  # how they are rounded
    labels = values.integers(0, len(CLASSES), count)
    shown = np.ones(count, bool)
    return Tracks(ids, boxes, scores, labels, shown, ~shown, np.zeros(count), 0.1)


@pytest.mark.parametrize("seed", range(20))
def test_the_tracks_are_drawn_as_in_python(seed: int) -> None:
    tracks = _tracks(seed)
    picture = np.random.default_rng(seed).integers(0, 256, (*SIZE, 3), np.uint8)
    rows = zip(tracks.ids, tracks.labels, tracks.boxes, tracks.scores, strict=True)
    data = np.array(SIZE, np.int32).tobytes() + picture.tobytes()
    data += np.int32(len(tracks.ids)).tobytes()
    for number, label, box, score in rows:
        data += np.array([number, label], np.int64).tobytes()
        data += np.array([*box, score], np.float64).tobytes()

    drawn = run_tool("draw", *CLASSES, data=data)

    expected = picture.copy()
    draw_tracks(expected, tracks, CLASSES)
    assert not np.array_equal(expected, picture)
    np.testing.assert_array_equal(
        np.frombuffer(drawn, np.uint8).reshape(picture.shape), expected
    )
