"""Follow the boxes of an object detector from frame to frame.

Each frame: predict every track, match the detections with the predicted boxes,
correct the matched tracks, remove those missing for too long and start a track for
every other detection. The loop follows SORT (Bewley et al., arXiv:1602.00763);
`iou_threshold` and `max_age` are its IOU_min and T_Lost. Boxes are y1, x1, y2, x2
and times are in seconds.
"""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from motkit.tracking import kalman
from motkit.tracking.kalman import MotionNoise, States
from motkit.tracking.matching import match

TIME_TOLERANCE = 1e-6  # seconds, for the rounding of summed frame times


@dataclass(frozen=True)
class TrackerConfig:
    iou_threshold: float = 0.2  # least overlap of a detection with its track
    min_hits: int = 2  # detections that confirm a track, the first one included
    max_age: float = 1.0  # seconds without a detection until a track is removed
    motion_noise: MotionNoise = MotionNoise()


DEFAULT_CONFIG = TrackerConfig()


class Detections(NamedTuple):
    """What the detector found in one frame."""

    boxes: np.ndarray  # (n, 4)
    scores: np.ndarray  # (n,)
    labels: np.ndarray  # (n,)


_NOTHING = Detections(np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int))


def _within(age: np.ndarray, limit: float, dt: float) -> np.ndarray:
    """Whether each age is at most `limit`, counted in whole frames.

    A limit in seconds rarely ends on a frame: three frames of a 29.97 fps video
    take 0.1001 s and count as 0.1 s. So an age passes if it is less than half a
    frame over the limit. At exactly half a frame it does not: the shorter time wins.
    """
    within: np.ndarray = age < limit + dt / 2 - TIME_TOLERANCE
    return within


class Tracks(NamedTuple):
    """The live tracks after a frame, one row each."""

    ids: np.ndarray
    boxes: np.ndarray  # (n, 4)
    scores: np.ndarray  # of the last matched detection
    labels: np.ndarray  # voted over all matched detections
    confirmed: np.ndarray  # bool: matched `min_hits` times
    lost: np.ndarray  # bool: the last detector run did not find it
    age: np.ndarray  # seconds since the last match
    dt: float  # seconds of this frame

    def visible(self, keep_lost: float = 0.0) -> "Tracks":
        """Return the confirmed tracks; lost ones for `keep_lost` seconds at most."""
        shown = self.confirmed & (~self.lost | _within(self.age, keep_lost, self.dt))
        columns = [name for name in self._fields if name != "dt"]
        return self._replace(**{name: getattr(self, name)[shown] for name in columns})


class _Table(NamedTuple):
    """What the tracker keeps about its live tracks, one row each."""

    mean: np.ndarray
    covariance: np.ndarray
    ids: np.ndarray
    labels: np.ndarray
    weights: np.ndarray  # of the label vote
    scores: np.ndarray
    hits: np.ndarray
    age: np.ndarray
    lost: np.ndarray

    @property
    def states(self) -> States:
        return States(self.mean, self.covariance)


def _as_boxes(boxes: np.ndarray) -> np.ndarray:
    """Return the boxes as an (n, 4) array; `[]` stands for no box.

    Any other shape is refused: reshaping it would make up boxes.
    """
    array = np.asarray(boxes, dtype=float)
    if array.shape == (0,):
        return array.reshape(0, 4)
    if array.ndim != 2 or array.shape[1] != 4:
        raise ValueError(f"boxes must have shape (n, 4), got {array.shape}")
    return array


def _as_row(values: np.ndarray, name: str, kind: type | None) -> np.ndarray:
    """Return the values as an (n,) array; any other shape is refused.

    `None` keeps their type.
    """
    array = np.asarray(values, dtype=kind)
    if array.ndim != 1:
        raise ValueError(f"{name} must have shape (n,), got {array.shape}")
    return array


def _as_labels(labels: np.ndarray) -> np.ndarray:
    """Return the labels as an (n,) array of whole numbers.

    5.0 stands for 5, as some detectors give their classes as floats. Rounding 1.7
    would make up a class, and no whole number stands for NaN.
    """
    array = _as_row(labels, "labels", None)
    if array.dtype.kind not in "iub":  # not of whole numbers already
        array = array.astype(float)
        whole = (np.abs(array) < 2.0**63) & (array == np.floor(array))
        if not whole.all():
            raise ValueError(f"labels must be whole numbers, got {array[~whole][0]}")
    return array.astype(int, copy=False)


def _new_tracks(found: Detections, first_id: int, noise: MotionNoise) -> _Table:
    count = len(found.boxes)
    return _Table(
        *kalman.start(found.boxes, noise),
        ids=first_id + np.arange(count),
        labels=found.labels,
        weights=found.scores,
        scores=found.scores,
        hits=np.ones(count, dtype=int),
        age=np.zeros(count),
        lost=np.zeros(count, dtype=bool),
    )


def _keep(table: _Table, rows: np.ndarray) -> _Table:
    return _Table(*(column[rows] for column in table))


def _join(first: _Table, second: _Table) -> _Table:
    return _Table(*(np.concatenate(pair) for pair in zip(first, second, strict=True)))


def _predicted(table: _Table, dt: float, noise: MotionNoise) -> _Table:
    states = kalman.predict(table.states, dt, noise)
    return table._replace(**states._asdict(), age=table.age + dt)


def _voted(
    table: _Table, rows: np.ndarray, found: Detections
) -> tuple[np.ndarray, np.ndarray]:
    """Return the labels and counts: a weighted majority vote (Boyer and Moore, 1991).

    A track keeps one label and one count. A detection with that label adds its
    score, another one takes its score away, and below zero the new label takes
    over. A label with more than half of all the score is always the one kept.
    """
    labels, weights = table.labels.copy(), table.weights.copy()
    change = np.where(found.labels == labels[rows], found.scores, -found.scores)
    count = weights[rows] + change
    labels[rows] = np.where(count < 0, found.labels, labels[rows])
    weights[rows] = np.abs(count)
    return labels, weights


def _matched(table: _Table, rows: np.ndarray, found: Detections) -> _Table:
    """Correct the tracks in `rows` with their detections; all others are lost."""
    states = kalman.correct(table.states, rows, found.boxes)
    labels, weights = _voted(table, rows, found)
    scores, hits, age = table.scores.copy(), table.hits.copy(), table.age.copy()
    scores[rows] = found.scores
    hits[rows] += 1
    age[rows] = 0
    lost = np.ones(len(table.ids), dtype=bool)
    lost[rows] = False
    return _Table(*states, table.ids, labels, weights, scores, hits, age, lost)


class Tracker:
    """Gives every object an id that stays while the object is followed."""

    def __init__(self, config: TrackerConfig = DEFAULT_CONFIG) -> None:
        self.config = config
        self.dropped_detections = 0  # without a finite score and a box with an area
        self._next_id = 0
        self._table = self._start(_NOTHING)

    def update(self, detections: Detections | None, dt: float) -> Tracks:
        """Advance by `dt` seconds and return all live tracks.

        `None` means that the detector did not run on this frame: the tracks only
        move. Empty detections mean that it ran and found nothing, so they are lost.
        """
        if not 0 < dt < np.inf:
            raise ValueError(f"dt must be a positive number of seconds, got {dt}")
        found = None if detections is None else self._usable(detections)
        table = _predicted(self._table, dt, self.config.motion_noise)
        if found is not None:
            table = self._associate(table, found, dt)
        self._table = table
        return self._report(dt)

    def _usable(self, detections: Detections) -> Detections:
        """Check the arrays and drop the detections that cannot be used.

        A score that is not finite would stay in the label vote of its track for good.
        """
        boxes = _as_boxes(detections.boxes)
        scores = _as_row(detections.scores, "scores", float)
        labels = _as_labels(detections.labels)
        counts = len(boxes), len(scores), len(labels)
        if len(set(counts)) != 1:
            raise ValueError("{} boxes, {} scores and {} labels".format(*counts))
        sized = (boxes[:, 2:] > boxes[:, :2]).all(axis=1)
        usable = np.isfinite(boxes).all(axis=1) & sized & np.isfinite(scores)
        self.dropped_detections += int((~usable).sum())
        return Detections(boxes[usable], scores[usable], labels[usable])

    def _associate(self, table: _Table, found: Detections, dt: float) -> _Table:
        """Give the detections to tracks, remove old tracks and start new ones."""
        predicted = kalman.boxes_of(table.states)
        rows, used = match(predicted, found.boxes, self.config.iou_threshold)
        matched = Detections(*(column[used] for column in found))
        table = _matched(table, rows, matched)
        table = _keep(table, _within(table.age, self.config.max_age, dt))
        rest = Detections(*(np.delete(column, used, axis=0) for column in found))
        return _join(table, self._start(rest))

    def _start(self, found: Detections) -> _Table:
        tracks = _new_tracks(found, self._next_id, self.config.motion_noise)
        self._next_id += len(tracks.ids)
        return tracks

    def _report(self, dt: float) -> Tracks:
        """Copy the table into what the caller gets."""
        table = self._table
        return Tracks(
            ids=table.ids.copy(),
            boxes=kalman.boxes_of(table.states),
            scores=table.scores.copy(),
            labels=table.labels.copy(),
            confirmed=table.hits >= self.config.min_hits,
            lost=table.lost.copy(),
            age=table.age.copy(),
            dt=dt,
        )
