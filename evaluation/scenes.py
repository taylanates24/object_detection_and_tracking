"""Synthetic traffic: the true objects and, separately, what a detector would report.

The objects move on simple paths and the detector errors are random. The scenes
show that the tracker became better or worse; they do not measure its accuracy on
real video.

Boxes are y1, x1, y2, x2 in a 1280 x 720 image. Every box and score is rounded to
4 decimals before it is used or hashed, so that a last-digit difference between
math libraries does not change the input. `RandomState` is used because its
streams are frozen (NumPy NEP 19).
"""

import hashlib
from collections.abc import Callable
from typing import NamedTuple

import numpy as np

HEIGHT, WIDTH = 720, 1280
DECIMALS = 4
FALSE_SCORE = 0.5  # of the false and the extra boxes
FALSE_LABEL = 2

Box = tuple[float, float, float, float]


class Trajectory(NamedTuple):
    """One object: straight motion, with an optional sideways sway and growth."""

    first: int
    last: int
    y: float
    x: float
    vy: float
    vx: float
    height: float
    width: float
    label: int = 2
    hidden: tuple[tuple[int, int], ...] = ()  # frame ranges without a true box
    sway: float = 0.0
    growth: float = 0.0  # relative size change per frame


class Noise(NamedTuple):
    """The errors of the detector."""

    miss: float = 0.0  # probability that a box is missing
    jitter: float = 0.0  # standard deviation of each edge, relative to the box size
    false_per_frame: float = 0.0  # mean number of false boxes
    score: float = 0.8
    score_spread: float = 0.05


class Scene(NamedTuple):
    seed: int
    frames: int
    objects: Callable[[np.random.RandomState], list[Trajectory]]
    noise: Noise = Noise()
    extra_boxes: tuple[tuple[int, Box], ...] = ()  # (frame, box) added as they are
    fps: float = 30.0


class Truth(NamedTuple):
    """The true objects of one frame."""

    ids: np.ndarray
    boxes: np.ndarray  # (n, 4)
    labels: np.ndarray


class Detections(NamedTuple):
    """The detector output of one frame."""

    boxes: np.ndarray  # (m, 4)
    labels: np.ndarray
    scores: np.ndarray


def _rounded(values: np.ndarray) -> np.ndarray:
    return np.round(values, DECIMALS) + 0.0  # the addition turns -0.0 into 0.0


def _box_at(item: Trajectory, frame: int) -> np.ndarray | None:
    """Return the box of an object, or None if it is not visible in the image."""
    if not item.first <= frame <= item.last:
        return None
    if any(start <= frame < end for start, end in item.hidden):
        return None
    age = frame - item.first
    scale = (1 + item.growth) ** age
    y = item.y + item.vy * age
    x = item.x + item.vx * age + item.sway * np.sin(age / 4)
    box = np.array([y, x, y + item.height * scale, x + item.width * scale])
    inside = box[2] > 0 and box[3] > 0 and box[0] < HEIGHT and box[1] < WIDTH
    return box if inside else None


def truth(scene: Scene) -> list[Truth]:
    """Return the true boxes of every frame; the id of an object is its index."""
    objects = scene.objects(np.random.RandomState(scene.seed))
    frames = []
    for frame in range(scene.frames):
        seen = [
            (number, box, item.label)
            for number, item in enumerate(objects)
            if (box := _box_at(item, frame)) is not None
        ]
        ids = np.array([number for number, _, _ in seen], dtype=int)
        boxes = np.array([box for _, box, _ in seen]).reshape(-1, 4)
        labels = np.array([label for _, _, label in seen], dtype=int)
        frames.append(Truth(ids, _rounded(boxes), labels))
    return frames


def _detect(
    rng: np.random.RandomState, noise: Noise, true: Truth, extra: list[Box]
) -> Detections:
    """Return noisy true boxes, minus the missed ones, plus false and extra boxes."""
    size = np.tile(true.boxes[:, 2:] - true.boxes[:, :2], 2)
    noisy = true.boxes + rng.normal(size=true.boxes.shape) * noise.jitter * size
    scores = noise.score + rng.normal(size=len(true.boxes)) * noise.score_spread
    keep = rng.random_sample(len(true.boxes)) >= noise.miss
    false_count = rng.poisson(noise.false_per_frame)
    corner = rng.random_sample((false_count, 2)) * [HEIGHT - 80, WIDTH - 80]
    side = 30 + rng.random_sample((false_count, 2)) * 60
    rows = [noisy[keep], np.hstack([corner, corner + side])]
    rows.append(np.array(extra, dtype=float).reshape(-1, 4))
    boxes = _rounded(np.vstack(rows))
    added = len(boxes) - int(keep.sum())
    scores = np.r_[scores[keep], np.full(added, FALSE_SCORE)].clip(0.05, 0.99)
    labels = np.r_[true.labels[keep], np.full(added, FALSE_LABEL)].astype(int)
    return Detections(boxes, labels, _rounded(scores))


def detections(scene: Scene, true: list[Truth]) -> list[Detections]:
    """Return what the detector reports in every frame."""
    rng = np.random.RandomState(scene.seed + 1)
    return [
        _detect(
            rng,
            scene.noise,
            frame_truth,
            [box for at, box in scene.extra_boxes if at == frame],
        )
        for frame, frame_truth in enumerate(true)
    ]


def _line(kind: str, frame: int, tag: str, box: np.ndarray) -> str:
    values = ",".join(f"{value:.{DECIMALS}f}" for value in box)
    return f"{kind},{frame},{tag},{values}"


def input_digest(true: list[Truth], detected: list[Detections]) -> str:
    """Return the SHA-256 of the true and the detected boxes, written as text."""
    lines = []
    for frame, (objects, found) in enumerate(zip(true, detected, strict=True)):
        lines += [
            _line("T", frame, f"{number},{label}", box)
            for number, box, label in zip(*objects, strict=True)
        ]
        lines += [
            _line("D", frame, f"{label},{score:.{DECIMALS}f}", box)
            for box, label, score in zip(*found, strict=True)
        ]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def _crossing(rng: np.random.RandomState) -> list[Trajectory]:
    """Three pairs that pass each other; one object of each pair is hidden then."""
    objects = []
    for pair in range(3):
        y = 100 + 200 * pair
        meet = 24 + pair
        objects.append(Trajectory(0, 59, y, 60, 0, 12, 100, 90, label=2))
        other = Trajectory(0, 59, y + 8, 60 + 24 * meet, 0, -12, 90, 80, label=0)
        objects.append(other._replace(hidden=((meet - 1, meet + 2),)))
    return objects


def _short_occlusion(rng: np.random.RandomState) -> list[Trajectory]:
    """Every object disappears twice, for 2 or 3 frames."""
    objects = []
    for lane in range(6):
        start = 15 + 5 * lane
        hidden = ((start, start + 2 + lane % 2), (start + 25, start + 28))
        objects.append(
            Trajectory(
                0,
                79,
                60 + 100 * lane,
                40,
                0.3 * lane,
                4 + 1.5 * lane,
                80,
                90,
                hidden=hidden,
            )
        )
    return objects


def _long_occlusion(rng: np.random.RandomState) -> list[Trajectory]:
    """Five objects disappear for 18 frames while five new ones enter."""
    hidden = [
        Trajectory(
            0,
            99,
            60 + 110 * lane,
            80 + 60 * lane,
            0,
            1.0 * lane,
            90,
            110,
            hidden=((20 + 3 * lane, 38 + 3 * lane),),
        )
        for lane in range(5)
    ]
    entering = [
        Trajectory(45 + 6 * lane, 99, 60 + 110 * lane, 900, 0, 3, 80, 90, label=3)
        for lane in range(5)
    ]
    return hidden + entering


def _turnover(rng: np.random.RandomState) -> list[Trajectory]:
    """New objects enter where earlier ones left."""
    objects = []
    for lane in range(6):
        start = int(rng.randint(0, 8))
        while start < 140:
            speed = 14 + 8 * rng.random_sample()
            life = int(rng.randint(18, 40))
            y = 40 + 110 * lane
            objects.append(Trajectory(start, start + life, y, 30, 0, speed, 80, 100))
            start += life + int(rng.randint(5, 14))
    return objects


def _rush(rng: np.random.RandomState) -> list[Trajectory]:
    """More than 30 objects at the same time, entering one after another."""
    return [
        Trajectory(
            int(number * 1.2),
            89,
            20 + 100 * (number // 6),
            30 + 200 * (number % 6),
            0.2,
            1.5,
            70,
            80,
            label=number % 8,
        )
        for number in range(38)
    ]


def _traffic(
    count: int,
    speed: float,
    life: tuple[int, int] = (40, 90),
    size: tuple[int, int] = (40, 130),
    frames: int = 120,
) -> Callable[[np.random.RandomState], list[Trajectory]]:
    """Objects of random size, speed and lifetime, some entering during the scene."""

    def make(rng: np.random.RandomState) -> list[Trajectory]:
        objects = []
        for _ in range(count):
            height, width = rng.uniform(*size, 2)
            start = int(rng.randint(-20, frames - 20))
            objects.append(
                Trajectory(
                    first=max(start, 0),
                    last=start + int(rng.randint(*life)),
                    y=rng.uniform(20, 600),
                    x=rng.uniform(50, 1100),
                    vy=rng.normal() * speed * 0.3,
                    vx=rng.normal() * speed,
                    height=height,
                    width=width,
                    label=int(rng.randint(0, 8)),
                    sway=rng.uniform(0, speed),
                    growth=rng.normal() * 0.004,
                )
            )
        return objects

    return make


def _slow(rng: np.random.RandomState) -> list[Trajectory]:
    """Small objects that move around 1 pixel per frame or less."""
    return [
        Trajectory(
            0,
            119,
            40 + 80 * (number % 8),
            100 + 450 * (number // 8),
            0.15 * (number % 3),
            0.35 + 0.05 * number,
            36,
            30 + number,
            label=0,
        )
        for number in range(16)
    ]


_BROKEN_BOX: Box = (300.0, 300.0, 380.0, 299.0)  # x2 = x1 - 1: no area for calc_iou
_DENSE = _traffic(16, 5, life=(50, 80), frames=80)
_CALM = Noise(jitter=0.02)

SCENES: dict[str, Scene] = {
    "crossing": Scene(7, 60, _crossing, _CALM),
    "short_occlusion": Scene(107, 80, _short_occlusion, _CALM),
    "long_occlusion": Scene(207, 100, _long_occlusion, _CALM),
    "turnover": Scene(307, 150, _turnover, Noise(jitter=0.02, miss=0.02)),
    "rush": Scene(407, 90, _rush, _CALM),
    "missed": Scene(507, 120, _traffic(24, 4), Noise(jitter=0.03, miss=0.25)),
    "false_boxes": Scene(
        607, 120, _traffic(24, 4), Noise(jitter=0.03, miss=0.05, false_per_frame=1.5)
    ),
    "jitter": Scene(707, 120, _traffic(24, 3), Noise(jitter=0.09, miss=0.05)),
    "slow": Scene(807, 120, _slow, Noise(jitter=0.02, miss=0.1)),
    "low_fps": Scene(
        907,
        120,
        _traffic(30, 22, life=(12, 40)),
        Noise(jitter=0.04, miss=0.08, false_per_frame=0.3),
        fps=5.0,
    ),
    "low_score": Scene(
        1007,
        120,
        _traffic(24, 4),
        Noise(jitter=0.03, miss=0.02, score=0.47, score_spread=0.08),
    ),
    "broken_box": Scene(
        1107,
        80,
        _DENSE,
        _CALM,
        tuple((frame, _BROKEN_BOX) for frame in range(6, 80, 9)),
    ),
    "invalid_box": Scene(
        1207,
        80,
        _DENSE,
        _CALM,
        (
            (20, (300.0, 300.0, 380.0, float("inf"))),
            (40, (300.0, 300.0, 380.0, float("nan"))),
        ),
    ),
}
