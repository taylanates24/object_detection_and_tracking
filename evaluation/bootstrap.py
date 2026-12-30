"""Scores over many videos, and how sure the difference of two trackers is.

A video is a dict of `Counts`: "all" boxes, and one entry per category. Sums are
added up over the videos before a score is computed. "mean" is the mean over the
categories that have a true box.

For the difference, videos are drawn with replacement and both trackers get the
same draw (a paired bootstrap). The interval holds 95% of the differences.
"""

from dataclasses import fields
from typing import Any

import numpy as np

from evaluation.metrics import Counts

METRICS = ("HOTA", "IDF1", "MOTA", "AssA", "IDSW")
COUNTS = ("IDSW",)  # numbers; the other metrics are fractions
ALL = "all"


def _row(counts: Counts) -> np.ndarray:
    return np.hstack([getattr(counts, item.name) for item in fields(Counts)])


def _counts(row: np.ndarray) -> Counts:
    """Undo `_row`, also for a sum of rows."""
    empty = Counts()
    ends = np.cumsum([np.size(getattr(empty, item.name)) for item in fields(Counts)])
    parts = dict(zip(fields(Counts), np.split(row, ends[:-1]), strict=True))
    values: dict[str, Any] = {
        item.name: part if np.ndim(getattr(empty, item.name)) else part.item()
        for item, part in parts.items()
    }
    return Counts(**values)


def _tables(videos: list[dict[str, Counts]]) -> dict[str, np.ndarray]:
    """Per group, one row per video."""
    return {name: np.array([_row(v[name]) for v in videos]) for name in videos[0]}


def _means(classes: dict[str, Counts]) -> dict[str, float]:
    present = [counts.scores() for counts in classes.values() if counts.true]
    return {key: float(np.mean([s[key] for s in present])) for key in METRICS}


def scores(videos: list[dict[str, Counts]]) -> dict[str, Any]:
    """Return the scores of all boxes, their mean over categories, and each one."""
    sums = {name: _counts(table.sum(axis=0)) for name, table in _tables(videos).items()}
    everything = sums.pop(ALL).scores()
    return {
        ALL: {key: everything[key] for key in METRICS},
        "mean": _means(sums),
        "classes": {
            name: {key: counts.scores()[key] for key in METRICS}
            for name, counts in sums.items()
            if counts.true
        },
    }


def _resampled(sums: dict[str, np.ndarray], number: int) -> np.ndarray:
    """The scores of one draw: all boxes, then the mean over the categories."""
    rows = {name: _counts(table[number]) for name, table in sums.items()}
    everything = rows.pop(ALL).scores()
    mean = _means(rows)
    return np.array([[everything[k] for k in METRICS], [mean[k] for k in METRICS]])


def paired_difference(
    first: list[dict[str, Counts]],
    second: list[dict[str, Counts]],
    repeats: int = 10_000,
    seed: int = 0,
) -> dict[str, Any]:
    """Return `second - first` of every score, with its 95% interval.

    Both lists hold the same videos in the same order.
    """
    if len(first) != len(second):
        raise ValueError(f"{len(first)} and {len(second)} videos cannot be paired")
    rng = np.random.RandomState(seed)
    draws = rng.randint(0, len(first), (repeats, len(first)))
    times = np.array([np.bincount(draw, minlength=len(first)) for draw in draws])
    before, after = (
        {name: times @ table for name, table in _tables(videos).items()}
        for videos in (first, second)
    )
    samples = np.array(
        [_resampled(after, i) - _resampled(before, i) for i in range(repeats)]
    )
    low, high = np.percentile(samples, [2.5, 97.5], axis=0)
    old, new = scores(first), scores(second)
    return {
        group: {
            key: [new[group][key] - old[group][key], low[g, k], high[g, k]]
            for k, key in enumerate(METRICS)
        }
        for g, group in enumerate((ALL, "mean"))
    }
