"""Properties that hold for any input, tried on random traffic with fixed seeds."""

import numpy as np
import pytest

from motkit.tracking import Detections, Tracker, Tracks

DT = 1 / 30
SEEDS = range(8)


def _traffic(seed: int, frames: int = 60) -> list[Detections]:
    """Moving objects, seen with noise, with some misses and false boxes."""
    rng = np.random.RandomState(seed)
    start = rng.uniform(0, 600, (8, 2))
    size = rng.uniform(30, 100, (8, 2))
    speed = rng.uniform(-6, 6, (8, 2))
    video = []
    for frame in range(frames):
        corner = start + speed * frame
        true = np.hstack([corner, corner + size])[rng.random_sample(8) < 0.85]
        noisy = true + rng.normal(0, 2, true.shape)
        false = rng.uniform(0, 600, (rng.poisson(0.5), 2))
        boxes = np.vstack([noisy, np.hstack([false, false + 40])])
        scores = rng.uniform(0.4, 1.0, len(boxes))
        video.append(Detections(boxes, scores, rng.randint(0, 3, len(boxes))))
    return video


def _track(video: list[Detections]) -> list[Tracks]:
    tracker = Tracker()
    return [tracker.update(found, DT) for found in video]


def _changed(video: list[Detections], scale: float, shift: float) -> list[Detections]:
    return [found._replace(boxes=found.boxes * scale + shift) for found in video]


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("scale, shift", [(1.0, 250.0), (3.0, 0.0), (0.5, -40.0)])
def test_moving_or_resizing_the_image_does_the_same_to_the_tracks(
    seed: int, scale: float, shift: float
) -> None:
    video = _traffic(seed)

    plain = _track(video)
    changed = _track(_changed(video, scale, shift))

    for before, after in zip(plain, changed, strict=True):
        assert after.ids.tolist() == before.ids.tolist()
        assert after.lost.tolist() == before.lost.tolist()
        assert after.labels.tolist() == before.labels.tolist()
        np.testing.assert_allclose(after.boxes, before.boxes * scale + shift, atol=1e-6)


@pytest.mark.parametrize("seed", SEEDS)
def test_the_order_of_the_detections_changes_only_the_ids(seed: int) -> None:
    video = _traffic(seed)
    rng = np.random.RandomState(seed)
    orders = [rng.permutation(len(found.boxes)) for found in video]
    shuffled = [
        Detections(*(column[order] for column in found))
        for found, order in zip(video, orders, strict=True)
    ]

    renamed: dict[int, int] = {}
    for first, second in zip(_track(video), _track(shuffled), strict=True):
        here = np.lexsort(first.boxes.T)
        there = np.lexsort(second.boxes.T)
        np.testing.assert_allclose(second.boxes[there], first.boxes[here])
        assert second.lost[there].tolist() == first.lost[here].tolist()
        for one, other in zip(first.ids[here], second.ids[there], strict=True):
            assert renamed.setdefault(one, other) == other
    assert len(set(renamed.values())) == len(renamed)


@pytest.mark.parametrize("seed", SEEDS)
def test_an_id_is_never_given_again(seed: int) -> None:
    seen: set[int] = set()
    highest = -1
    for tracks in _track(_traffic(seed, frames=150)):
        ids = tracks.ids.tolist()
        new = [number for number in ids if number not in seen]
        assert len(set(ids)) == len(ids)
        assert all(number > highest for number in new)
        seen.update(ids)
        highest = max(seen, default=-1)
    assert len(seen) > 30  # tracks were started and removed along the way


@pytest.mark.parametrize("seed", SEEDS)
def test_six_short_frames_predict_what_one_long_frame_does(seed: int) -> None:
    video = _traffic(seed, frames=20)
    stepped, jumped = Tracker(), Tracker()
    for found in video:
        stepped.update(found, DT)
        jumped.update(found, DT)
    for _ in range(6):
        last = stepped.update(None, DT)

    once = jumped.update(None, 6 * DT)

    np.testing.assert_allclose(last.boxes, once.boxes)
    np.testing.assert_allclose(last.age, once.age)
