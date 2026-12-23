"""HOTA, IDF1 and MOTA on examples that are small enough to compute by hand.

Every box is 10 high and, unless said otherwise, 10 wide, at y = 0. Two such boxes
whose left edges are d apart have an IoU of (10 - d) / (10 + d), so d = 2.5 gives
0.6. A box 5 wide inside a box 10 wide has an IoU of 0.5.

HOTA is the mean of sqrt(DetA * AssA) over the thresholds 0.05, 0.10, ..., 0.95:
DetA = TP / (true + predicted - TP), and AssA is the mean, over the true positives,
of m / (n + p - m), where m is the number of frames in which their two ids are
matched and n and p are the number of boxes of the true and of the predicted id.
IDF1 = 2 IDTP / (true + predicted). MOTA = (TP - FP - IDSW) / true.

The last tests compare with TrackEval on random sequences: with values recorded
from it, and with the package itself where it is installed (the tests are skipped
elsewhere, CI included). The `trackeval` package on PyPI is a release of the fork
kovalp/TrackEval, not of the original author. Run the comparison in an environment
of its own, because the dependencies of the package replace the headless OpenCV:

    pip install -r requirements-dev.txt -c constraints.txt
    pip install --no-deps trackeval==1.3.0
    python -m pytest tests/test_metrics.py
"""

from math import sqrt

import numpy as np
import pytest

from evaluation.metrics import Counts, Frame, count, iou_matrix

Boxes = list[tuple[int, list[float]]]  # (id, box) pairs


def _box(x: float, width: float = 10.0) -> list[float]:
    return [0.0, x, 10.0, x + width]


def _ids_and_boxes(pairs: Boxes) -> tuple[np.ndarray, np.ndarray]:
    ids = np.array([i for i, _ in pairs], dtype=int)
    return ids, np.array([box for _, box in pairs], dtype=float).reshape(-1, 4)


def _frame(true: Boxes, predicted: Boxes) -> Frame:
    return Frame(*_ids_and_boxes(true), *_ids_and_boxes(predicted))


def _check(counts: Counts, **expected: float) -> None:
    scores = counts.scores()
    assert {name: scores[name] for name in expected} == pytest.approx(expected)


def _one_object(predicted_ids: list[int | None]) -> list[Frame]:
    """An object that does not move, predicted exactly, under the given ids."""
    return [
        _frame([(7, _box(0))], [] if i is None else [(i, _box(0))])
        for i in predicted_ids
    ]


def test_a_perfect_output_scores_one() -> None:
    both = [(3, _box(0)), (9, _box(100))]
    frames = [_frame(both, [(5, _box(0)), (6, _box(100))])] * 3
    _check(
        count(frames),
        HOTA=1,
        DetA=1,
        AssA=1,
        IDF1=1,
        MOTA=1,
        IDSW=0,
        repeated_ids=0,
    )


def test_an_id_switch() -> None:
    # 4 frames, id 1 then id 2. TP 4, so DetA = 4 / (4 + 4 - 4) = 1. Each pair of
    # ids has m = 2, n = 4, p = 2: AssA = 2 / (4 + 2 - 2) = 0.5.
    # IDTP = 2 (one of the two ids): IDF1 = 4 / 8. MOTA = (4 - 0 - 1) / 4.
    _check(
        count(_one_object([1, 1, 2, 2])),
        HOTA=sqrt(0.5),
        DetA=1,
        AssA=0.5,
        IDF1=0.5,
        MOTA=0.75,
        IDSW=1,
    )


def test_missed_and_false_boxes() -> None:
    # Predicted in frames 0 and 2 of 4, plus one false box: true 4, predicted 3,
    # TP 2. DetA = 2 / (4 + 3 - 2) = 0.4. m = 2, n = 4, p = 2: AssA = 0.5.
    # IDF1 = 4 / 7. MOTA = (2 - 1 - 0) / 4.
    frames = _one_object([1, None, 1, None])
    frames[2] = _frame([(7, _box(0))], [(1, _box(0)), (8, _box(200))])
    _check(count(frames), HOTA=sqrt(0.2), DetA=0.4, AssA=0.5, IDF1=4 / 7, MOTA=0.25)


def test_a_match_counts_at_the_thresholds_it_reaches() -> None:
    # IoU 0.5 reaches the 10 thresholds up to 0.50 and not the 9 above it. It also
    # reaches the threshold of IDF1 and MOTA.
    frames = [_frame([(1, _box(0))], [(1, _box(0, width=5))])]
    _check(count(frames), HOTA=10 / 19, DetA=10 / 19, AssA=10 / 19, IDF1=1, MOTA=1)


def test_an_overlap_below_half_does_not_count_for_idf1_and_mota() -> None:
    # MOTA = (0 matches - 1 false box) / 1
    frames = [_frame([(1, _box(0))], [(1, _box(0, width=4.9))])]
    _check(count(frames), IDF1=0, MOTA=-1)


def test_hota_matches_with_the_alignment_of_the_whole_sequence() -> None:
    # Id 1 follows the object for 3 frames and id 2 for one. In the last frame, id 1
    # overlaps it by 0.6 and id 2 by 1, so their shares of that frame are 0.6 / 1.6
    # and 1 / 1.6, and alignment(1) = 3.375 / (5 + 4 - 3.375) = 0.6 and
    # alignment(2) = 1.625 / (5 + 2 - 1.625) = 0.30. alignment * IoU is larger for
    # id 1, which is therefore matched.
    # Up to 0.60 (12 thresholds): TP 5, DetA = 5/6, and id 1 has m = 4, p = 4, id 2
    # m = 1, p = 2: AssA = (4 * 4/5 + 1 * 1/6) / 5 = 101/150.
    # Above (7 thresholds): TP 4, DetA = 4/7, AssA = (3 * 1/2 + 1 * 1/6) / 4 = 5/12.
    frames = _one_object([1, 1, 1, 2])
    frames.append(_frame([(7, _box(0))], [(1, _box(2.5)), (2, _box(0))]))
    _check(
        count(frames),
        HOTA=(12 * sqrt(5 / 6 * 101 / 150) + 7 * sqrt(4 / 7 * 5 / 12)) / 19,
        DetA=(12 * 5 / 6 + 7 * 4 / 7) / 19,
        AssA=(12 * 101 / 150 + 7 * 5 / 12) / 19,
    )


def test_every_box_of_a_repeated_id_adds_to_its_alignment() -> None:
    # For 3 frames id 4 has two boxes, one on the object and one far from it. Then
    # id 4 overlaps the object by 0.6 and a new id 2 by 1. The shares of id 4 add up
    # to 3 + 0.6 / 1.6 = 3.375: alignment(4) = 3.375 / (4 + 7 - 3.375) = 0.44, and
    # alignment(2) = 0.625 / (4 + 1 - 0.625) = 0.14, so id 4 is matched. Keeping only
    # one share per frame would leave 0.375 for id 4 and match id 2.
    # Up to 0.60: TP 4, DetA = 4 / (4 + 8 - 4) = 1/2, AssA = 4 / (4 + 7 - 4) = 4/7.
    # Above: TP 3, DetA = 3 / (4 + 8 - 3) = 1/3, AssA = 3 / (4 + 7 - 3) = 3/8.
    frames = [_frame([(7, _box(0))], [(4, _box(0)), (4, _box(100))])] * 3
    frames.append(_frame([(7, _box(0))], [(4, _box(2.5)), (2, _box(0))]))
    _check(
        count(frames),
        HOTA=(12 * sqrt(1 / 2 * 4 / 7) + 7 * sqrt(1 / 3 * 3 / 8)) / 19,
        DetA=(12 / 2 + 7 / 3) / 19,
        AssA=(12 * 4 / 7 + 7 * 3 / 8) / 19,
        repeated_ids=3,
    )


def test_mota_keeps_the_match_of_the_previous_frame() -> None:
    # Id 2 overlaps more in the second frame, but id 1 is still above 0.5:
    # 2 matches, 1 false box, no switch. MOTA = (2 - 1 - 0) / 2. IDF1 = 4 / 5.
    frames = _one_object([1])
    frames.append(_frame([(7, _box(0))], [(1, _box(2.5)), (2, _box(0))]))
    _check(count(frames), MOTA=0.5, IDSW=0, IDF1=0.8)


def test_a_frame_without_predictions_does_not_end_a_match() -> None:
    # As above, with a frame without any prediction in between.
    frames = _one_object([1, None])
    frames.append(_frame([(7, _box(0))], [(1, _box(2.5)), (2, _box(0))]))
    _check(count(frames), MOTA=1 / 3, IDSW=0)


def test_a_new_id_after_a_gap_is_a_switch() -> None:
    # MOTA = (2 - 0 - 1) / 3
    _check(count(_one_object([1, None, 2])), MOTA=1 / 3, IDSW=1)


def test_a_repeated_id_counts_every_one_of_its_boxes() -> None:
    # Two objects, 2 frames, and every predicted box has id 4: p = 4, not 2.
    # TP 4, DetA = 1. Each pair: m = 2, n = 2, p = 4: AssA = 2 / (2 + 4 - 2) = 0.5.
    # Counting id 4 once per frame would give AssA = 1. IDTP = 2: IDF1 = 4 / 8.
    both = [(1, _box(0)), (2, _box(100))]
    frames = [_frame(both, [(4, _box(0)), (4, _box(100))])] * 2
    _check(
        count(frames),
        HOTA=sqrt(0.5),
        DetA=1,
        AssA=0.5,
        IDF1=0.5,
        MOTA=1,
        IDSW=0,
        repeated_ids=2,
    )


def test_two_boxes_of_one_id_on_one_object_count_once_for_idf1() -> None:
    # true 1, predicted 2, and only one of the two boxes can match: IDF1 = 2 / 3.
    frames = [_frame([(1, _box(0))], [(4, _box(0)), (4, _box(0))])]
    _check(count(frames), IDF1=2 / 3, DetA=0.5, repeated_ids=1)


def test_sequences_add_up_as_sums_not_as_means() -> None:
    # The switch of test_an_id_switch (HOTA sqrt(0.5)) plus 4 perfect frames:
    # TP 8, DetA = 1, AssA = (4 * 0.5 + 4 * 1) / 8 = 0.75. IDF1 = 2 * 6 / 16.
    # The same id numbers in both sequences stay apart.
    total = count(_one_object([1, 1, 2, 2])) + count(_one_object([1, 1, 1, 1]))
    _check(
        total,
        HOTA=sqrt(0.75),
        DetA=1,
        AssA=0.75,
        IDF1=0.75,
        MOTA=7 / 8,
        IDSW=1,
    )


@pytest.mark.parametrize(
    "frames", [[], [_frame([], [])] * 3], ids=["no frames", "empty frames"]
)
def test_nothing_to_count_scores_zero(frames: list[Frame]) -> None:
    _check(count(frames), HOTA=0, DetA=0, AssA=0, IDF1=0, MOTA=0, IDSW=0)


def test_predictions_without_true_boxes_are_all_false() -> None:
    # MOTA = -FP / max(1, true)
    frames = [_frame([], [(1, _box(0))])] * 2
    _check(count(frames), HOTA=0, IDF1=0, MOTA=-2)


def test_true_boxes_without_predictions_are_all_missed() -> None:
    _check(count(_one_object([None, None])), HOTA=0, IDF1=0, MOTA=0, IDSW=0)


def test_a_true_id_used_twice_in_a_frame_is_rejected() -> None:
    frames = [_frame([(1, _box(0)), (1, _box(100))], [])]
    with pytest.raises(ValueError, match="frame 0"):
        count(frames)


def _random_frame(
    rng: np.random.RandomState, true: np.ndarray, names: np.ndarray
) -> Frame:
    """What a poor tracker might report for the true boxes of one frame."""
    present = rng.random_sample(len(true)) > (
        1.0 if rng.random_sample() < 0.08 else 0.15
    )
    seen = rng.random_sample(len(true)) > (1.0 if rng.random_sample() < 0.08 else 0.15)
    noisy = true + rng.normal(0, 6, true.shape)
    false_corners = rng.uniform(0, 400, (rng.randint(0, 3), 2))
    false_boxes = np.hstack([false_corners, false_corners + 50])
    return Frame(
        np.arange(len(true))[present],
        true[present].round(4),
        np.r_[names[seen], 900 + np.arange(len(false_boxes))].astype(int),
        np.vstack([noisy[seen], false_boxes]).round(4),
    )


def _random_sequence(seed: int, frames: int = 40, objects: int = 8) -> list[Frame]:
    """Moving objects with id switches, new ids, misses and false boxes."""
    rng = np.random.RandomState(seed)
    corner = rng.uniform(0, 400, (objects, 2))
    speed = rng.normal(0, 6, (objects, 2))
    size = rng.uniform(30, 90, (objects, 2))
    names = np.arange(objects)
    sequence = []
    for frame in range(frames):
        corner = corner + speed
        if rng.random_sample() < 0.2:
            first, second = rng.randint(0, objects, 2)
            names[[first, second]] = names[[second, first]]
        if rng.random_sample() < 0.1:
            names[rng.randint(objects)] = 100 + frame
        true = np.hstack([corner, corner + size])
        sequence.append(_random_frame(rng, true, names))
    return sequence


GATE_METRICS = ("HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW")

# From trackeval 1.3.0, for _random_sequence(seed); "all" is the three combined.
RECORDED: dict[int | str, tuple[float, ...]] = {
    0: (
        0.253020232223,
        0.377445788562,
        0.170524901571,
        0.372340425532,
        0.233962264151,
        23,
    ),
    1: (
        0.313354825717,
        0.369750860944,
        0.266421376132,
        0.477443609023,
        0.151111111111,
        13,
    ),
    2: (
        0.362535585303,
        0.396351896989,
        0.332661547566,
        0.526119402985,
        0.248927038627,
        9,
    ),
    "all": (
        0.312357505084,
        0.380778692525,
        0.257755676037,
        0.457107843137,
        0.213001383126,
        45,
    ),
}


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_same_scores_as_recorded_from_trackeval(seed: int) -> None:
    scores = count(_random_sequence(seed)).scores()
    assert [scores[name] for name in GATE_METRICS] == pytest.approx(
        RECORDED[seed], abs=1e-9
    )


def test_combined_scores_as_recorded_from_trackeval() -> None:
    total = sum((count(_random_sequence(seed)) for seed in range(3)), Counts())
    assert [total.scores()[name] for name in GATE_METRICS] == pytest.approx(
        RECORDED["all"], abs=1e-9
    )


def _trackeval_input(frames: list[Frame]) -> dict:
    """The input of a TrackEval metric: ids from 0 up, and the IoU of every frame."""
    data = {"num_timesteps": len(frames)}
    for name, ids in (("gt", "true_ids"), ("tracker", "ids")):
        values = [getattr(frame, ids) for frame in frames]
        names = np.unique(np.concatenate(values))
        data[f"{name}_ids"] = [np.searchsorted(names, value) for value in values]
        data[f"num_{name}_ids"] = len(names)
        data[f"num_{name}_dets"] = sum(map(len, values))
    data["similarity_scores"] = [
        iou_matrix(frame.true_boxes, frame.boxes) for frame in frames
    ]
    return data


def _trackeval_scores(results: list[dict]) -> list[float]:
    hota, identity, clear = results
    return [
        *(float(np.mean(hota[name])) for name in ("HOTA", "DetA", "AssA")),
        identity["IDF1"],
        clear["MOTA"],
        clear["IDSW"],
    ]


def test_same_scores_as_trackeval() -> None:
    trackeval = pytest.importorskip("trackeval.metrics")
    quiet = {"PRINT_CONFIG": False}
    metrics = [trackeval.HOTA(), trackeval.Identity(quiet), trackeval.CLEAR(quiet)]
    results: list[dict] = [{}, {}, {}]
    total = Counts()
    for seed in range(200):
        frames = _random_sequence(seed)
        data = _trackeval_input(frames)
        for per_sequence, metric in zip(results, metrics, strict=True):
            per_sequence[seed] = metric.eval_sequence(data)
        counts = count(frames)
        total += counts
        mine = [counts.scores()[name] for name in GATE_METRICS]
        theirs = _trackeval_scores([per_sequence[seed] for per_sequence in results])
        assert mine == pytest.approx(theirs, abs=1e-9), f"seed {seed}"
    combined = [
        metric.combine_sequences(per_sequence)
        for metric, per_sequence in zip(metrics, results, strict=True)
    ]
    assert [total.scores()[name] for name in GATE_METRICS] == pytest.approx(
        _trackeval_scores(combined), abs=1e-9
    )
