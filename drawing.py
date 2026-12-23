"""Draw tracks into a frame."""

from collections.abc import Sequence

import cv2
import numpy as np

from tracking import Tracks

# one colour per label of the BDD100K model, as blue, green, red
COLORS = (
    (255, 255, 0),
    (0, 255, 255),
    (241, 101, 72),
    (128, 128, 0),
    (128, 0, 128),
    (0, 0, 255),
    (128, 0, 128),
    (128, 0, 0),
    (128, 0, 128),
    (255, 0, 255),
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
    origin = (x1 - 2, y1 + height)
    cv2.putText(image, text, origin, FONT, SCALE, color, 1, cv2.LINE_AA)


def draw_tracks(
    image: np.ndarray,
    tracks: Tracks,
    class_names: tuple[str, ...],
    colors: Sequence[tuple[int, int, int]] = COLORS,
) -> None:
    """Draw the box, class and score of every track into the image."""
    for box, label, score in zip(
        tracks.boxes, tracks.labels, tracks.scores, strict=True
    ):
        draw_box(image, box, colors[label], f"{class_names[label]}| {score:.02f}")
