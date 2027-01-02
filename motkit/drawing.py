"""Draw tracks into a frame."""

from collections.abc import Sequence

import cv2
import numpy as np

from motkit.tracking import Tracks

# distinct colours, as blue, green, red; the colour of a track follows its id
COLORS = (
    (75, 25, 230),
    (75, 180, 60),
    (25, 225, 255),
    (200, 130, 0),
    (48, 130, 245),
    (180, 30, 145),
    (240, 240, 70),
    (230, 50, 240),
    (60, 245, 210),
    (190, 190, 250),
)
FONT = cv2.FONT_HERSHEY_PLAIN
SCALE = 0.8


def draw_box(
    image: np.ndarray, box: Sequence[float], color: tuple[int, int, int], text: str
) -> None:
    """Draw a box given as y1, x1, y2, x2, the text inside its upper left corner."""
    y1, x1, y2, x2 = (round(float(edge)) for edge in box)  # OpenCV needs integers
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    (_, height), _ = cv2.getTextSize(text, FONT, SCALE, 1)
    origin = (x1 + 3, y1 + height)  # one free column after the left line
    cv2.putText(image, text, origin, FONT, SCALE, color, 1, cv2.LINE_AA)


def caption(name: str, number: int, score: float) -> str:
    """Return the text of a track: its class, id and score."""
    return f"{name} {number} {score:.2f}"


def draw_tracks(
    image: np.ndarray,
    tracks: Tracks,
    class_names: tuple[str, ...],
    colors: Sequence[tuple[int, int, int]] = COLORS,
) -> None:
    """Draw the box, class, id and score of every track into the image.

    A colour is used again after `len(colors)` ids.
    """
    rows = zip(tracks.ids, tracks.boxes, tracks.labels, tracks.scores, strict=True)
    for number, box, label, score in rows:
        text = caption(class_names[label], number, score)
        draw_box(image, box, colors[number % len(colors)], text)
