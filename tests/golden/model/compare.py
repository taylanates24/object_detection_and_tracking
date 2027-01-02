"""Compare the boxes of a run with the recorded ones.

The same model gives numbers that differ a little from one CPU to another, so boxes
are not compared row by row: in every picture, the boxes of a class are matched one
to one by overlap, and each pair has to be close. The tracker gives new ids in the
order of the detections, which follows the scores, so ids are compared by what they
stand for: an id of the record is one id of the run, in every frame.
"""

from typing import NamedTuple

import numpy as np

from motkit.tracking.matching import match

SCORE_TOLERANCE = 0.001
BOX_TOLERANCE = 0.01  # pixels
# A box whose score is below this may be in one of the two only: its score may be
# on the other side of the threshold of 0.4 on another CPU.
NEAR_THRESHOLD = 0.401
MATCH_IOU = 0.5  # to pair a box of the run with a recorded one


class Boxes(NamedTuple):
    """The boxes of one picture or frame."""

    ids: np.ndarray  # (n,), of the tracks; 0 for the detections of a picture
    labels: np.ndarray  # (n,)
    scores: np.ndarray  # (n,)
    boxes: np.ndarray  # (n, 4), y1, x1, y2, x2 in pixels


Record = dict[str, Boxes]  # one entry for each picture or frame

NO_BOXES = Boxes(
    np.zeros(0, dtype=int), np.zeros(0, dtype=int), np.zeros(0), np.zeros((0, 4))
)


class Result(NamedTuple):
    """What a comparison found."""

    problems: list[str]
    matched: int  # pairs of a recorded box and a box of the run
    box: float  # the largest difference of a coordinate in a pair, pixels
    score: float  # the largest difference of a score in a pair

    def summary(self) -> str:
        return (
            f"{self.matched} boxes matched; largest difference: box {self.box:.5f} px, "
            f"score {self.score:.6f}"
        )


def _unmatched(where: str, what: str, one: Boxes, used: np.ndarray) -> list[str]:
    """Return a problem for every box without a partner, but those near 0.4."""
    return [
        f"{where}: {what} box of class {one.labels[row]} with score "
        f"{one.scores[row]:.4f} at {np.round(one.boxes[row], 1).tolist()}"
        for row in range(len(one.labels))
        if row not in used and not one.scores[row] < NEAR_THRESHOLD
    ]


def _rows_of(one: Boxes, label: int) -> Boxes:
    return Boxes(*(column[one.labels == label] for column in one))


class _Comparison:
    """Collects the result, one class of one picture or frame at a time."""

    def __init__(self) -> None:
        self.problems: list[str] = []
        self.matched = 0
        self.box = 0.0
        self.score = 0.0
        self._ids: dict[int, int] = {}  # of the record: of the run
        self._back: dict[int, int] = {}  # of the run: of the record

    def add(self, where: str, expected: Boxes, actual: Boxes) -> None:
        rows, used = match(expected.boxes, actual.boxes, MATCH_IOU)
        self.problems += _unmatched(where, "missing", expected, rows)
        self.problems += _unmatched(where, "new", actual, used)
        for row, column in zip(rows, used, strict=True):
            self._add_pair(where, expected, actual, (row, column))

    def _add_pair(
        self, where: str, expected: Boxes, actual: Boxes, pair: tuple[int, int]
    ) -> None:
        row, column = pair
        box = float(np.abs(expected.boxes[row] - actual.boxes[column]).max())
        score = float(abs(expected.scores[row] - actual.scores[column]))
        self.matched += 1
        self.box = max(self.box, box)
        self.score = max(self.score, score)
        which = f"{where}: box of class {expected.labels[row]}"
        if not (box <= BOX_TOLERANCE and score <= SCORE_TOLERANCE):
            self.problems.append(f"{which} differs by {box:.4f} px, score {score:.5f}")
        self._check_id(which, int(expected.ids[row]), int(actual.ids[column]))

    def _check_id(self, which: str, recorded: int, found: int) -> None:
        now = self._ids.setdefault(recorded, found)
        of = self._back.setdefault(found, recorded)
        if now != found or of != recorded:
            self.problems.append(
                f"{which} with recorded id {recorded} has id {found}; id {recorded} "
                f"was id {now} before, and id {found} stood for recorded id {of}"
            )


def compare(expected: Record, actual: Record) -> Result:
    """Compare the boxes of a run, `actual`, with the recorded ones."""
    comparison = _Comparison()
    for key in dict.fromkeys([*expected, *actual]):
        first, second = expected.get(key, NO_BOXES), actual.get(key, NO_BOXES)
        for label in np.union1d(first.labels, second.labels):
            comparison.add(key, _rows_of(first, label), _rows_of(second, label))
    return Result(
        comparison.problems, comparison.matched, comparison.box, comparison.score
    )


def same_objects(expected: Record, actual: Record) -> tuple[int, int]:
    """Return how many boxes are the same object, and how many boxes there are.

    The same object is a box of the same class with an IoU of at least `MATCH_IOU`.
    For engines, whose numbers are too far from those of the CPU to be compared one
    by one. The boxes are counted on the side that has more of them, picture by
    picture.
    """
    matched, total = 0, 0
    for key in dict.fromkeys([*expected, *actual]):
        first, second = expected.get(key, NO_BOXES), actual.get(key, NO_BOXES)
        total += max(len(first.labels), len(second.labels))
        for label in np.intersect1d(first.labels, second.labels):
            of_first, of_second = _rows_of(first, label), _rows_of(second, label)
            matched += len(match(of_first.boxes, of_second.boxes, MATCH_IOU)[0])
    return matched, total
