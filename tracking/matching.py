"""Which detection belongs to which track: overlap, then one to one assignment.

As in SORT (Bewley et al., arXiv:1602.00763): the assignment with the largest total
IoU, without the pairs under a minimum overlap. Boxes are y1, x1, y2, x2.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment


def _area(boxes: np.ndarray) -> np.ndarray:
    """Return the area of boxes (..., 4); a box turned inside out has none."""
    area: np.ndarray = np.clip(boxes[..., 2:] - boxes[..., :2], 0, None).prod(axis=-1)
    return area


def iou(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Return the IoU of every box in `first` (n, 4) with every box in `second` (m, 4).

    The result is (n, m). A pair without any area has an IoU of 0.
    """
    top_left = np.maximum(first[:, None, :2], second[None, :, :2])
    bottom_right = np.minimum(first[:, None, 2:], second[None, :, 2:])
    shared = _area(np.concatenate([top_left, bottom_right], axis=-1))
    union = _area(first)[:, None] + _area(second)[None, :] - shared
    nothing = np.zeros_like(shared)
    ratio: np.ndarray = np.divide(shared, union, out=nothing, where=union > 0)
    return ratio


def match(
    tracks: np.ndarray, detections: np.ndarray, threshold: float
) -> tuple[np.ndarray, np.ndarray]:
    """Pair track boxes with detected boxes.

    Returns the rows of the matched tracks and, in the same order, the rows of their
    detections. A box is in one pair at most.
    """
    overlap = iou(tracks, detections)
    rows, columns = linear_sum_assignment(overlap, maximize=True)
    enough = overlap[rows, columns] >= threshold
    return rows[enough], columns[enough]
