"""HOTA, IDF1 and MOTA of a tracker's output, kept as sums so that sequences add up.

- HOTA: Luiten et al., "HOTA: A Higher Order Metric for Evaluating Multi-Object
  Tracking", IJCV 2021, arXiv:2009.07736.
- IDF1: Ristani et al., "Performance Measures and a Data Set for Multi-Target,
  Multi-Camera Tracking", 2016, arXiv:1609.01775.
- MOTA: Bernardin and Stiefelhagen, "Evaluating Multiple Object Tracking
  Performance: The CLEAR MOT Metrics", 2008.

The papers leave some matching details open. There this follows TrackEval
(https://github.com/JonathonLuiten/TrackEval): the alignment score that HOTA
matches with, the bonus that keeps a match of the previous frame in MOTA, and
frames without a true or a predicted box, which leave that memory as it was.

Boxes are y1, x1, y2, x2. True ids are distinct within a frame. A predicted id that
is used twice in one frame counts twice, as the definitions say: both boxes belong
to one predicted trajectory. `repeated_ids` reports such boxes, because MOTA does
not penalise them.
"""

from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
from scipy.optimize import linear_sum_assignment

ALPHAS = np.arange(1, 20) / 20  # the localisation thresholds of HOTA, 0.05 to 0.95
MATCH_IOU = 0.5  # the threshold of IDF1 and MOTA
EPS = float(np.finfo(float).eps)


class Frame(NamedTuple):
    """The true and the predicted boxes of one frame, each box with an id."""

    true_ids: np.ndarray
    true_boxes: np.ndarray  # (n, 4)
    ids: np.ndarray
    boxes: np.ndarray  # (m, 4)


def _no_matches() -> np.ndarray:
    return np.zeros(len(ALPHAS))


@dataclass
class Counts:
    """Sums over frames; `a + b` holds the sums of both sequences together."""

    true: int = 0  # true boxes
    predicted: int = 0  # predicted boxes
    tp: np.ndarray = field(default_factory=_no_matches)  # HOTA, one per threshold
    association: np.ndarray = field(default_factory=_no_matches)  # summed over tp
    id_tp: int = 0  # IDF1 true positives
    matched: int = 0  # MOTA true positives
    switches: int = 0
    repeated_ids: int = 0

    def __add__(self, other: "Counts") -> "Counts":
        return Counts(
            **{name: getattr(self, name) + getattr(other, name) for name in vars(self)}
        )

    def scores(self) -> dict[str, float]:
        """Return the metrics as fractions, and the two counts IDSW and repeated_ids."""
        detection = self.tp / np.maximum(1, self.true + self.predicted - self.tp)
        association = self.association / np.maximum(1, self.tp)
        false_positives = self.predicted - self.matched
        return {
            "HOTA": float(np.sqrt(detection * association).mean()),
            "DetA": float(detection.mean()),
            "AssA": float(association.mean()),
            "IDF1": 2 * self.id_tp / max(1, self.true + self.predicted),
            "MOTA": (self.matched - false_positives - self.switches)
            / max(1, self.true),
            "IDSW": self.switches,
            "repeated_ids": self.repeated_ids,
        }


class _Sequence(NamedTuple):
    """A sequence in which every id is an index from 0 up."""

    true: list[np.ndarray]  # per frame
    pred: list[np.ndarray]
    ious: list[np.ndarray]  # per frame, true boxes by predicted boxes
    true_lengths: np.ndarray  # per true id, the number of its boxes
    pred_lengths: np.ndarray


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Intersection over union of every box of `a` with every box of `b`."""
    low = np.maximum(a[:, None, :2], b[None, :, :2])
    high = np.minimum(a[:, None, 2:], b[None, :, 2:])
    intersection = np.clip(high - low, 0, None).prod(axis=2)
    area_a = np.clip(a[:, 2:] - a[:, :2], 0, None).prod(axis=1)
    area_b = np.clip(b[:, 2:] - b[:, :2], 0, None).prod(axis=1)
    union = area_a[:, None] + area_b[None, :] - intersection
    iou: np.ndarray = np.divide(
        intersection, union, out=np.zeros_like(intersection), where=union > 0
    )
    return iou


def _index(ids: list[np.ndarray]) -> tuple[list[np.ndarray], np.ndarray]:
    """Replace every id by its index; also return the number of boxes of each id."""
    if not ids:
        return [], np.zeros(0, dtype=int)
    names, lengths = np.unique(np.concatenate(ids), return_counts=True)
    return [np.searchsorted(names, frame) for frame in ids], lengths


def _hota_matches(sequence: _Sequence) -> np.ndarray:
    """Count, per threshold, the frames in which each pair of ids is matched."""
    shape = (len(sequence.true_lengths), len(sequence.pred_lengths))
    frames = list(zip(sequence.true, sequence.pred, sequence.ious, strict=True))
    overlap = np.zeros(shape)
    for true, pred, iou in frames:
        total = iou.sum(axis=0)[None, :] + iou.sum(axis=1)[:, None] - iou
        share = np.divide(iou, total, out=np.zeros_like(iou), where=total > EPS)
        # add.at, not +=, which adds only once for an id that is in a frame twice
        np.add.at(overlap, (true[:, None], pred[None, :]), share)
    lengths = sequence.true_lengths[:, None] + sequence.pred_lengths[None, :]
    alignment = overlap / (lengths - overlap)

    matches = np.zeros((len(ALPHAS), *shape))
    for true, pred, iou in frames:
        scores = alignment[true[:, None], pred[None, :]] * iou
        rows, cols = linear_sum_assignment(-scores)
        threshold, pair = np.nonzero(iou[rows, cols] >= ALPHAS[:, None] - EPS)
        np.add.at(matches, (threshold, true[rows[pair]], pred[cols[pair]]), 1)
    return matches


def _hota_sums(sequence: _Sequence) -> tuple[np.ndarray, np.ndarray]:
    """Return the true positives and their summed association, per threshold."""
    matches = _hota_matches(sequence)
    lengths = sequence.true_lengths[:, None] + sequence.pred_lengths[None, :]
    association = matches**2 / np.maximum(1, lengths - matches)
    return matches.sum(axis=(1, 2)), association.sum(axis=(1, 2))


def _id_true_positives(sequence: _Sequence) -> int:
    """Pair true and predicted ids one to one so that they share the most frames."""
    together = np.zeros((len(sequence.true_lengths), len(sequence.pred_lengths)))
    for true, pred, iou in zip(
        sequence.true, sequence.pred, sequence.ious, strict=True
    ):
        rows, cols = np.nonzero(iou >= MATCH_IOU)
        # a repeated id can overlap a true box twice; the frame counts once
        pairs = np.unique(np.stack([true[rows], pred[cols]]), axis=1)
        together[pairs[0], pairs[1]] += 1
    rows, cols = linear_sum_assignment(-together)
    return int(together[rows, cols].sum())


def _clear_matches(sequence: _Sequence) -> tuple[int, int]:
    """Match frame by frame, as MOTA does; return the matches and the id switches."""
    matched = switches = 0
    last: dict[int, int] = {}  # the last predicted id of every true id
    previous: dict[int, int] = {}  # the same, in the previous frame only
    for true, pred, iou in zip(
        sequence.true, sequence.pred, sequence.ious, strict=True
    ):
        if not len(true) or not len(pred):
            continue
        before = np.array([previous.get(i, -1) for i in true.tolist()])
        kept = before[:, None] == pred[None, :]
        scores = np.where(iou >= MATCH_IOU - EPS, 1000 * kept + iou, 0)
        rows, cols = linear_sum_assignment(-scores)
        good = scores[rows, cols] > 0
        previous = dict(
            zip(true[rows[good]].tolist(), pred[cols[good]].tolist(), strict=True)
        )
        matched += len(previous)
        switches += sum(last.get(i, k) != k for i, k in previous.items())
        last.update(previous)
    return matched, switches


def count(frames: list[Frame]) -> Counts:
    """Return the sums of one sequence."""
    for number, frame in enumerate(frames):
        if len(np.unique(frame.true_ids)) != len(frame.true_ids):
            raise ValueError(f"a true id is used twice in frame {number}")
    true, true_lengths = _index([frame.true_ids for frame in frames])
    pred, pred_lengths = _index([frame.ids for frame in frames])
    ious = [iou_matrix(frame.true_boxes, frame.boxes) for frame in frames]
    result = Counts(
        true=int(true_lengths.sum()),
        predicted=int(pred_lengths.sum()),
        repeated_ids=sum(len(ids) - len(np.unique(ids)) for ids in pred),
    )
    if result.true and result.predicted:
        sequence = _Sequence(true, pred, ious, true_lengths, pred_lengths)
        result.tp, result.association = _hota_sums(sequence)
        result.id_tp = _id_true_positives(sequence)
        result.matched, result.switches = _clear_matches(sequence)
    return result
