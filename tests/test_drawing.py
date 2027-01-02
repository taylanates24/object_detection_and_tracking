"""`motkit/drawing.py`: the boxes and texts of the tracks."""

import numpy as np

from motkit.drawing import COLORS, caption, draw_box, draw_tracks
from motkit.tracking import Detections, Tracker, Tracks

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


def test_the_text_starts_inside_the_left_line() -> None:
    image = np.zeros((100, 200, 3), np.uint8)
    draw_box(image, [20, 60, 80, 160], COLOR, "car 12 0.90")
    drawn = image[22:40].any(axis=2)  # below the top line
    assert not drawn[:, :59].any()  # nothing left of the line, at columns 59 to 61
    assert not drawn[:, 62].any()  # a free column, so the first letter stays apart
    assert drawn[:, 63:70].any()


def _tracks(lefts: list[int], labels: list[int]) -> Tracks:
    """New tracks, with the ids 0, 1 and so on, of boxes side by side."""
    boxes = np.array([[20.0, x, 100, x + 100] for x in lefts])
    scores = np.full(len(lefts), 0.9)
    return Tracker().update(Detections(boxes, scores, np.array(labels)), 1 / 30)


def test_the_text_holds_the_class_the_id_and_the_score() -> None:
    assert caption("car", 12, 0.904) == "car 12 0.90"


def test_two_tracks_of_one_class_are_told_apart() -> None:
    image = np.zeros((120, 400, 3), np.uint8)

    draw_tracks(image, _tracks([20, 220], [0, 0]), ("car",))

    first, second = image[24:40, 24:110].any(axis=2), image[24:40, 224:310].any(axis=2)
    assert first.any() and not np.array_equal(first, second)  # the texts
    assert image[60, 20].tolist() == list(COLORS[0])  # the left edges
    assert image[60, 220].tolist() == list(COLORS[1])


def test_the_colour_follows_the_id_and_not_the_class() -> None:
    image = np.zeros((120, 400, 3), np.uint8)

    draw_tracks(image, _tracks([20, 220], [1, 0]), ("a", "b"))

    assert image[60, 20].tolist() == list(COLORS[0])
    assert image[60, 220].tolist() == list(COLORS[1])


def test_an_id_stays_with_its_track_when_another_one_is_removed() -> None:
    tracker = Tracker()
    both = np.array([[20.0, 20, 100, 120], [20, 220, 100, 320]])
    tracker.update(Detections(both, np.full(2, 0.9), np.zeros(2, int)), 1 / 30)
    # two seconds later only the second object is found: the first track is removed
    tracks = tracker.update(Detections(both[1:], np.full(1, 0.9), np.zeros(1, int)), 2)
    image = np.zeros((120, 400, 3), np.uint8)

    draw_tracks(image, tracks, ("car",))

    assert tracks.ids.tolist() == [1]
    assert image[60, 220].tolist() == list(COLORS[1])


def test_the_colours_do_not_repeat_until_every_one_is_used() -> None:
    lefts = [120 * number for number in range(len(COLORS) + 1)]
    image = np.zeros((120, lefts[-1] + 120, 3), np.uint8)

    draw_tracks(image, _tracks(lefts, [0] * len(lefts)), ("car",))

    drawn = [tuple(image[60, x].tolist()) for x in lefts]
    assert len(set(drawn[:-1])) == len(COLORS)
    assert drawn[-1] == drawn[0]


def test_every_class_of_a_larger_model_is_drawn() -> None:
    image = np.zeros((120, 200, 3), np.uint8)
    names = tuple(f"class{number}" for number in range(80))

    draw_tracks(image, _tracks([20], [79]), names)

    assert image[60, 20].tolist() == list(COLORS[0])
