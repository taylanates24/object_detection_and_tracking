"""`drawing.py`: the boxes and texts of the tracks."""

import numpy as np

from drawing import draw_box, draw_tracks
from tracking import Detections, Tracker

COLOR = (1, 2, 3)


def test_box_is_drawn_at_the_nearest_pixel() -> None:
    image = np.zeros((100, 200, 3), np.uint8)
    draw_box(image, [20.0, 60.6, 80.0, 160.0], COLOR, "car")
    # the line is three pixels wide and centred at column 61
    assert np.flatnonzero(image[60, :100].any(axis=1)).tolist() == [60, 61, 62]


def test_box_and_label_are_drawn_at_the_box() -> None:
    image = np.zeros((100, 200, 3), np.uint8)
    draw_box(image, [20, 60, 80, 160], COLOR, "car| 0.50")
    assert image[50, 60].tolist() == list(COLOR)  # left edge
    assert image[80, 110].tolist() == list(COLOR)  # bottom edge
    assert image[24:40, 64:150].any()  # the text, inside the box
    assert not image[:15].any()
    assert not image[:, :50].any()


def test_every_track_is_drawn_in_the_colour_of_its_class() -> None:
    image = np.zeros((400, 400, 3), np.uint8)
    boxes = np.array([[100.0, 100, 180, 180], [300, 300, 380, 380]])
    detections = Detections(boxes, np.array([0.9, 0.9]), np.array([0, 1]))
    tracks = Tracker().update(detections, 1 / 30)

    draw_tracks(image, tracks, ("a", "b"), [(1, 2, 3), (4, 5, 6)])

    assert image[140, 100].tolist() == [1, 2, 3]  # the left edge of each box
    assert image[340, 300].tolist() == [4, 5, 6]
