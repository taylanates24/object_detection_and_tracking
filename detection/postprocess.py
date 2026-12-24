"""Turn the outputs of a model into detections in the pixels of the image.

A model returns `boxes` (n, 4), x1, y1, x2, y2 in the pixels of its input, and
`scores` (n, classes). A box is one detection at most, of its best class.
"""

import numpy as np

from detection.preprocess import Scale
from tracking import Detections
from tracking.matching import iou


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


def postprocess(
    boxes: np.ndarray,
    scores: np.ndarray,
    scale: Scale,
    score_thr: float,
    nms_iou: float | None,
) -> Detections:
    """Make detections from the outputs of a model for one image.

    Args:
        boxes: (n, 4), x1, y1, x2, y2 in the pixels of the model input.
        scores: (n, classes).
        scale: Of the image in the model input.
        score_thr: A box needs a best score above this. A score that is not a number
            is passed on, so that the tracker counts it as a dropped detection.
        nms_iou: Of the non maximum suppression in each class, or None for none.

    Returns:
        Boxes as y1, x1, y2, x2 in the pixels of the image, ordered by label and
        then by score.
    """
    labels = scores.argmax(axis=1)
    best = scores[np.arange(len(scores)), labels]
    candidates = np.flatnonzero(~(best <= score_thr))
    kept = [np.zeros(0, dtype=int)]
    for label in np.unique(labels[candidates]):
        rows = candidates[labels[candidates] == label]
        if nms_iou is None:
            order = np.argsort(-best[rows], kind="stable")
        else:
            order = nms(boxes[rows], best[rows], nms_iou)
        kept.append(rows[order])
    rows = np.concatenate(kept)
    x1, y1, x2, y2 = boxes[rows].T
    image_boxes = np.stack((y1 / scale.y, x1 / scale.x, y2 / scale.y, x2 / scale.x), 1)
    return Detections(image_boxes, best[rows], labels[rows])
