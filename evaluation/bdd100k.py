"""BDD100K MOT labels as the truth, and noisy detections made from them.

A label file holds one video: a list of frames with `labels`, each with `id`,
`category`, `box2d` and `attributes`. The rules of scoring are those of the official
evaluation (https://github.com/scalabel/scalabel) as far as written here; the two
were not compared. Each of the eight categories is scored on its own. Crowd boxes
and the other three categories are ignore regions: a reported box that matches no
object and has more than half of its area inside one of them is not counted.

No part of BDD100K is in this repository.
"""

import json
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from evaluation.metrics import MATCH_IOU, Counts, Frame, count, iou_matrix
from evaluation.scenes import HEIGHT, WIDTH, Detections, Truth

CLASSES = (
    "pedestrian",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
)
IGNORED = ("other person", "other vehicle", "trailer")
INSIDE = 0.5  # more of a box than this inside an ignore region: not counted

# the imitated detector; every value is chosen, none is measured
FALSE_PER_FRAME = 0.5
FALSE_SIDE = 60.0
FALSE_SCORE = 0.5
FALSE_LABEL = 2  # car
SCORE, SCORE_SPREAD = 0.8, 0.08
SCORE_RANGE = 0.41, 0.99  # above the threshold of `inference.yaml`
SMALL = 32 * 32  # pixels


class Noise(NamedTuple):
    """The errors of the imitated detector."""

    jitter: float  # standard deviation of each edge, relative to the box size
    miss: float  # probability that a box is missing
    small_miss: float  # the same, for boxes under `SMALL` pixels
    wrong_label: float  # probability of a random category


# `hard` draws a wrong category from all eight with the same probability, which
# floods the rare ones with false boxes: there, read the scores of all boxes.
PROFILES = {
    "normal": Noise(jitter=0.05, miss=0.10, small_miss=0.10, wrong_label=0.0),
    "hard": Noise(jitter=0.08, miss=0.08, small_miss=0.35, wrong_label=0.10),
}


Label = dict[str, Any]  # one entry of `labels` in a file
Reported = tuple[np.ndarray, np.ndarray, np.ndarray]  # ids, boxes and classes


class Labels(NamedTuple):
    """The labels of one frame."""

    truth: Truth  # the scored objects; `labels` are indices into `CLASSES`
    ignored: np.ndarray  # (n, 4) boxes of the ignore regions


def check_split(folder: Path, official_val: bool) -> None:
    """Stop before the official validation labels are used by accident."""
    if "val" in folder.resolve().parts and not official_val:
        raise SystemExit(
            f"{folder} is in a 'val' folder: the official validation split of "
            "BDD100K. Run it only when the settings are final, with --official-val."
        )


def _box(label: Label) -> list[float]:
    box = label["box2d"]
    return [box["y1"], box["x1"], box["y2"], box["x2"]]


def _boxes(labels: list[Label]) -> np.ndarray:
    return np.array([_box(label) for label in labels], dtype=float).reshape(-1, 4)


def _is_ignored(label: Label) -> bool:
    category = label["category"]
    if category not in CLASSES + IGNORED:
        raise ValueError(f"unknown category {category!r}")
    return category in IGNORED or bool((label.get("attributes") or {}).get("crowd"))


def read_video(path: Path) -> list[Labels]:
    """Read a label file. Ids become numbers in the order of their first frame."""
    content = json.loads(path.read_text())
    if [frame["frameIndex"] for frame in content] != list(range(len(content))):
        raise ValueError(f"{path.name}: the frames are not numbered 0, 1, 2, ...")
    numbers: dict[str, int] = {}
    frames = []
    for frame in content:
        labels = frame.get("labels") or []
        ignored = [label for label in labels if _is_ignored(label)]
        scored = [label for label in labels if not _is_ignored(label)]
        ids = [numbers.setdefault(label["id"], len(numbers)) for label in scored]
        categories = [CLASSES.index(label["category"]) for label in scored]
        truth = Truth(
            np.array(ids, dtype=int), _boxes(scored), np.array(categories, dtype=int)
        )
        frames.append(Labels(truth, _boxes(ignored)))
    return frames


def _detect(rng: np.random.RandomState, noise: Noise, truth: Truth) -> Detections:
    """Return noisy true boxes, minus the missed ones, plus false boxes."""
    count_ = len(truth.boxes)
    size = np.tile(truth.boxes[:, 2:] - truth.boxes[:, :2], 2)
    boxes = truth.boxes + rng.normal(size=truth.boxes.shape) * noise.jitter * size
    small = size[:, 0] * size[:, 1] < SMALL
    keep = rng.random_sample(count_) >= np.where(small, noise.small_miss, noise.miss)
    false_count = rng.poisson(FALSE_PER_FRAME)
    corner = rng.random_sample((false_count, 2)) * [HEIGHT - 80, WIDTH - 80]
    labels = truth.labels.copy()
    if noise.wrong_label:
        wrong = rng.random_sample(count_) < noise.wrong_label
        labels[wrong] = rng.randint(0, len(CLASSES), wrong.sum())
    scores = np.clip(SCORE + rng.normal(size=count_) * SCORE_SPREAD, *SCORE_RANGE)
    return Detections(
        np.vstack([boxes[keep], np.hstack([corner, corner + FALSE_SIDE])]),
        np.r_[labels[keep], np.full(false_count, FALSE_LABEL)].astype(int),
        np.r_[scores[keep], np.full(false_count, FALSE_SCORE)],
    )


def noisy_detections(frames: list[Labels], noise: Noise, seed: int) -> list[Detections]:
    """Return what the imitated detector reports in every frame of a video."""
    rng = np.random.RandomState(seed)
    return [_detect(rng, noise, frame.truth) for frame in frames]


def _mostly_inside(boxes: np.ndarray, regions: np.ndarray) -> np.ndarray:
    """Whether more than `INSIDE` of each box lies in one of the regions."""
    low = np.maximum(boxes[:, None, :2], regions[None, :, :2])
    high = np.minimum(boxes[:, None, 2:], regions[None, :, 2:])
    shared = np.clip(high - low, 0, None).prod(axis=2)
    area = np.clip(boxes[:, 2:] - boxes[:, :2], 0, None).prod(axis=1)
    inside: np.ndarray = (shared > INSIDE * area[:, None]).any(axis=1)
    return inside


def _counted(truth: np.ndarray, boxes: np.ndarray, ignored: np.ndarray) -> np.ndarray:
    """Which reported boxes count: the matched ones and those not in a region."""
    overlap = iou_matrix(truth, boxes)
    rows, cols = linear_sum_assignment(np.where(overlap >= MATCH_IOU, -overlap, 0))
    matched = np.zeros(len(boxes), dtype=bool)
    matched[cols[overlap[rows, cols] >= MATCH_IOU]] = True
    counted: np.ndarray = matched | ~_mostly_inside(boxes, ignored)
    return counted


def _frame(labels: Labels, reported: Reported, category: int | None) -> Frame:
    """The boxes of one category, or of all of them for `None`."""
    truth, (ids, boxes, classes) = labels.truth, reported
    if category is not None:
        ids, boxes = ids[classes == category], boxes[classes == category]
        of_category = truth.labels == category
        truth = Truth(*(column[of_category] for column in truth))
    keep = _counted(truth.boxes, boxes, labels.ignored)
    return Frame(truth.ids, truth.boxes, ids[keep], boxes[keep])


def video_counts(frames: list[Labels], reported: list[Reported]) -> dict[str, Counts]:
    """Return the sums of one video: "all" boxes, and each category on its own.

    `reported` holds the ids, boxes and categories the tracker gave for each frame.
    """
    categories = [("all", None), *((name, i) for i, name in enumerate(CLASSES))]
    return {
        name: count(
            [
                _frame(labels, boxes, category)
                for labels, boxes in zip(frames, reported, strict=True)
            ]
        )
        for name, category in categories
    }
