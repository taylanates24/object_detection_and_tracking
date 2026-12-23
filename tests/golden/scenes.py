"""Synthetic detection sequences that pin the behaviour of the tracker.

Boxes use the order of the detector: y1, x1, y2, x2.
"""

from collections.abc import Callable
from typing import NamedTuple


class Detection(NamedTuple):
    y1: float
    x1: float
    y2: float
    x2: float
    label: int
    score: float


class Settings(NamedTuple):
    min_hits: int = 2  # detections that confirm a track, the first one included
    skip_frame: int = 0  # frames without detection after each one with it


class Scene(NamedTuple):
    frame_count: int
    detections: Callable[[int], list[Detection]]
    settings: Settings = Settings()

    def frames(self) -> list[list[Detection]]:
        return [self.detections(frame) for frame in range(self.frame_count)]


def _box(
    y: float, x: float, size: tuple[float, float], label: int = 2, score: float = 0.9
) -> Detection:
    height, width = size
    return Detection(y, x, y + height, x + width, label, score)


def straight(frame: int) -> list[Detection]:
    """Constant velocities, one box too slow and one too fast for the threshold."""
    boxes = [
        _box(100, 100 + 0.6 * frame, (80, 60)),
        _box(300 + 2.3 * frame, 200 + 7.0 * frame, (90, 120), 3, 0.8),
        _box(500, 900 - 3.7 * frame, (70, 50), 0, 0.7),
    ]
    if 20 <= frame < 28:  # moves further than the IoU threshold allows
        boxes.append(_box(50, 100 + 40.0 * (frame - 20), (50, 60), 6, 0.6))
    if frame < 12:  # IoU with its previous box is close to the threshold
        boxes.append(_box(620, 100 + 45.0 * frame, (60, 100), 4, 0.9))
    if 12 <= frame < 24:  # small: its IoU depends on how pixels are counted
        boxes.append(_box(20, 700 + 11.0 * (frame - 12), (20, 20), 8, 0.9))
    return boxes


def crossing(frame: int) -> list[Detection]:
    """Two objects of different classes pass each other."""
    return [
        _box(200, 100 + 9.0 * frame, (100, 80), 2, 0.9),
        _box(212, 460 - 9.0 * frame, (100, 80), 0, 0.8),
    ]


def short_loss(frame: int) -> list[Detection]:
    """An object goes undetected for two and then for three frames."""
    boxes = [_box(100, 100 + 4.0 * frame, (80, 80), 2, 0.9)]
    if frame not in (10, 11, 20, 21, 22):
        boxes.append(
            _box(400, 500 + 3.0 * frame, (90, 60), 0, 0.5 + 0.01 * (frame % 7))
        )
    return boxes


def long_loss(frame: int) -> list[Detection]:
    """An object returns after 70 frames while new objects keep arriving."""
    boxes = [_box(100, 100 + 1.5 * frame, (80, 80))]
    if frame < 10 or frame >= 80:  # returns to the same place
        boxes.append(_box(400, 400, (90, 90), 0, 0.8))
    if frame >= 35:
        boxes.append(_box(200, 900 + 2.0 * frame, (60, 60), 1, 0.7))
    if frame >= 70:
        boxes += [
            _box(600, 100 + 200 * i + 2.0 * frame, (60, 60), i, 0.6 + 0.05 * i)
            for i in range(5)
        ]
    return boxes


def low_score(frame: int) -> list[Detection]:
    """Scores near the detector threshold, gaps, class flicker and isolated hits."""
    boxes = [_box(100, 100 + 2.0 * frame, (80, 80), 3 if frame % 7 == 3 else 2, 0.95)]
    if frame % 3 != 2:
        boxes.append(
            _box(
                300, 300 + 2.0 * frame, (60, 60), 0, round(0.41 + 0.01 * (frame % 5), 2)
            )
        )
    if frame in (5, 15, 25, 30):
        boxes.append(_box(500, 500, (40, 40), 9, 0.41))
    return boxes


def empty_frames(frame: int) -> list[Detection]:
    """Frames without any detection: at the start, for two frames and for eight."""
    if frame < 3 or frame in (10, 11) or 18 <= frame < 26:
        return []
    return [
        _box(100, 100 + 3.0 * frame, (80, 80)),
        _box(300, 600 - 3.0 * frame, (80, 80), 3, 0.7),
    ]


def skip_frames(frame: int) -> list[Detection]:
    """Two objects, run with the detector on every other frame."""
    return [
        _box(100, 100 + 6.0 * frame, (80, 80)),
        _box(300, 600 - 5.0 * frame, (90, 70), 3, 0.7),
    ]


def crowd(frame: int) -> list[Detection]:
    """24 objects on a grid; four leave and later four appear at once."""
    boxes = []
    for i in range(24):
        if frame >= 12 and i in (3, 4, 9, 15):
            continue
        row, column = divmod(i, 6)
        x = 40 + 200 * column + (1.0 + 0.3 * row) * frame
        boxes.append(_box(40 + 170 * row, x, (90, 70), i % 10, 0.5 + 0.01 * i))
    if frame >= 20:
        boxes += [
            _box(640, 40 + 200 * j + 1.7 * frame, (60, 60), j, 0.6) for j in range(4)
        ]
    return boxes


SCENES: dict[str, Scene] = {
    "straight": Scene(40, straight),
    "crossing": Scene(40, crossing),
    "short_loss": Scene(32, short_loss),
    "long_loss": Scene(90, long_loss),
    "low_score": Scene(32, low_score, Settings(min_hits=4)),
    "empty_frames": Scene(36, empty_frames),
    "skip_frames": Scene(30, skip_frames, Settings(skip_frame=1)),
    "crowd": Scene(32, crowd),
}
