"""Turn the outputs of a model into detections in the pixels of the image.

A model returns `boxes` (n, 4), x1, y1, x2, y2 in the pixels of its input, and
`scores` (n, classes). A box is one detection at most, of its best class, unless
several classes are asked for.
"""

from typing import NamedTuple

import numpy as np

from motkit.detection.preprocess import Scale
from motkit.tracking import Detections
from motkit.tracking.matching import iou


class Selection(NamedTuple):
    """Which outputs of a model become detections."""

    score_thr: float  # a detection needs a score above this
    nms_iou: float | None  # of the suppression in a class; None: none
    several_classes: bool = False  # a box may be a detection of more than one


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    """Greedy non maximum suppression.

    Returns the rows to keep, the best score first. A box is left out if its IoU
    with a kept box of a higher score is above `iou_threshold`.
    """
    order = np.argsort(-scores, kind="stable")
    keep = []
    while order.size:
        best, rest = order[0], order[1:]
        keep.append(best)
        overlap = iou(boxes[best][None], boxes[rest])[0]
        order = rest[~(overlap > iou_threshold)]
    return np.array(keep, dtype=int)


def _candidates(
    scores: np.ndarray, selection: Selection
) -> tuple[np.ndarray, np.ndarray]:
    """Return the box and the class of every score that may become a detection.

    With one class for a box, this is the best class of every box whose best score
    is above the threshold. With several, every score above the threshold counts, at
    most as many as the model has boxes, the best first. That is the rule of
    detection transformers such as D-FINE, which is used to measure their average
    precision. A score that is not a number is always among them.
    """
    if not selection.several_classes:
        labels = scores.argmax(axis=1)
        best = scores[np.arange(len(scores)), labels]
        rows = np.flatnonzero(~(best <= selection.score_thr))
        return rows, labels[rows]
    rows, labels = np.nonzero(~(scores <= selection.score_thr))
    values = scores[rows, labels]
    order = np.argsort(np.where(np.isnan(values), -np.inf, -values), kind="stable")
    order = order[: len(scores)]
    return rows[order], labels[order]


def postprocess(
    boxes: np.ndarray, scores: np.ndarray, scale: Scale, selection: Selection
) -> Detections:
    """Make detections from the outputs of a model for one image.

    Args:
        boxes: (n, 4), x1, y1, x2, y2 in the pixels of the model input.
        scores: (n, classes).
        scale: Of the image in the model input.
        selection: The threshold, the non maximum suppression and whether a box may
            have several classes. A score that is not a number is passed on, so
            that the tracker counts it as a dropped detection.

    Returns:
        Boxes as y1, x1, y2, x2 in the pixels of the image, ordered by label and
        then by score.
    """
    rows, labels = _candidates(scores, selection)
    values = scores[rows, labels]
    kept = [np.zeros(0, dtype=int)]
    for label in np.unique(labels):
        of_label = np.flatnonzero(labels == label)
        if selection.nms_iou is None:
            order = np.argsort(-values[of_label], kind="stable")
        else:
            order = nms(boxes[rows[of_label]], values[of_label], selection.nms_iou)
        kept.append(of_label[order])
    picked = np.concatenate(kept)
    x1, y1, x2, y2 = boxes[rows[picked]].T
    image_boxes = np.stack((y1 / scale.y, x1 / scale.x, y2 / scale.y, x2 / scale.x), 1)
    return Detections(image_boxes, values[picked], labels[picked])
