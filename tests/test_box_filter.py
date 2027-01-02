"""The constant velocity filter of `motkit.tracking.kalman`."""

import numpy as np
import pytest

from motkit.tracking import kalman
from motkit.tracking.kalman import MIN_SIZE, MotionNoise, States

NOISE = MotionNoise()
EVERY_PART = np.eye(4)  # the four parts of a box do not depend on each other


def _random_boxes(rng: np.random.RandomState, count: int) -> np.ndarray:
    corner = rng.uniform(0, 500, (count, 2))
    return np.hstack([corner, corner + rng.uniform(20, 120, (count, 2))])


def _moving_states(seed: int = 0, count: int = 5) -> States:
    """Return states with a velocity: a few noisy, moving detections were seen."""
    rng = np.random.RandomState(seed)
    boxes = _random_boxes(rng, count)
    states = kalman.start(boxes, NOISE)
    speed = np.tile(rng.uniform(-60, 60, (count, 2)), 2)
    for step in range(1, 5):
        states = kalman.predict(states, 0.04, NOISE)
        seen = boxes + speed * 0.04 * step + rng.normal(0, 1, boxes.shape)
        states = kalman.correct(states, np.arange(count), seen)
    return states


def test_a_new_state_has_the_box_and_no_velocity() -> None:
    states = kalman.start(np.array([[10.0, 20.0, 50.0, 80.0]]), NOISE)

    assert states.mean.tolist() == [[30.0, 50.0, 40.0, 60.0, 0.0, 0.0, 0.0, 0.0]]
    assert kalman.boxes_of(states).tolist() == [[10.0, 20.0, 50.0, 80.0]]


def test_the_first_uncertainty_is_one_measurement_and_the_initial_speed() -> None:
    """The same for every part of every box, whatever its size."""
    states = kalman.start(np.array([[0.0, 0.0, 40.0, 60.0], [0, 0, 4, 6]]), NOISE)

    expected = np.diag([1.0, NOISE.initial_speed**2])
    np.testing.assert_array_equal(states.covariance, [expected, expected])


def test_predict_moves_every_part_by_its_velocity() -> None:
    states = _moving_states()

    moved = kalman.predict(states, 0.5, NOISE)

    expected = states.mean[:, :4] + 0.5 * states.mean[:, 4:]
    np.testing.assert_allclose(moved.mean[:, :4], np.maximum(expected, MIN_SIZE))


def test_process_noise_of_every_part() -> None:
    """Q = q [[t^3/3, t^2/2], [t^2/2, t]] plus the random walk of the position."""
    states = kalman.start(np.array([[0.0, 0.0, 40.0, 60.0]]), NOISE)
    still = states._replace(covariance=np.zeros((1, 2, 2)))

    covariance = kalman.predict(still, 2.0, NOISE).covariance[0]

    intensity = NOISE.acceleration**2
    walk = NOISE.drift**2
    expected = [
        [intensity * 8 / 3 + walk * 2, intensity * 2],
        [intensity * 2, intensity * 2],
    ]
    np.testing.assert_allclose(covariance, expected)


@pytest.mark.parametrize("seed", range(5))
def test_six_small_steps_are_one_large_step(seed: int) -> None:
    states = _moving_states(seed)
    stepped = states
    for _ in range(6):
        stepped = kalman.predict(stepped, 0.1, NOISE)

    jumped = kalman.predict(states, 0.6, NOISE)

    np.testing.assert_allclose(stepped.mean, jumped.mean)
    np.testing.assert_allclose(stepped.covariance, jumped.covariance)


def test_a_slow_box_gets_its_speed() -> None:
    states = kalman.start(np.array([[100.0, 100.0, 180.0, 180.0]]), NOISE)
    for frame in range(1, 90):
        states = kalman.predict(states, 1 / 30, NOISE)
        x = 100 + 0.6 * frame
        seen = np.array([[100.0, x, 180.0, x + 80]])
        states = kalman.correct(states, np.array([0]), seen)

    assert states.mean[0, 5] == pytest.approx(0.6 * 30, rel=0.02)


def test_correct_moves_the_state_towards_the_box() -> None:
    states = kalman.start(np.array([[0.0, 0.0, 40.0, 40.0]]), NOISE)

    moved = kalman.correct(states, np.array([0]), np.array([[0.0, 10.0, 40.0, 50.0]]))

    # the state and the box are equally uncertain, so the result is halfway
    np.testing.assert_allclose(kalman.boxes_of(moved), [[0.0, 5.0, 40.0, 45.0]])
    np.testing.assert_allclose(moved.covariance[0, 0, 0], 1 / 2)


def test_correct_changes_only_the_given_rows() -> None:
    states = _moving_states()
    boxes = kalman.boxes_of(states)[[3, 1]] + 4

    moved = kalman.correct(states, np.array([3, 1]), boxes)

    for part, before in zip(moved, states, strict=True):
        np.testing.assert_array_equal(part[[0, 2, 4]], before[[0, 2, 4]])
        assert not np.array_equal(part[[1, 3]], before[[1, 3]])


def test_a_predicted_box_does_not_shrink_below_one_pixel() -> None:
    """The height would go below the limit; the width only reaches it."""
    mean = np.array([[10.0, 10.0, 5.0, 2.0, 0.0, 0.0, -20.0, -1.0]])
    states = States(mean, np.zeros((1, 2, 2)))

    moved = kalman.predict(states, 1.0, NOISE)

    assert moved.mean[0].tolist() == [10.0, 10.0, MIN_SIZE, 1.0, 0, 0, 0.0, -1.0]


@pytest.mark.parametrize("seed", range(5))
def test_the_covariance_stays_symmetric_and_positive(seed: int) -> None:
    rng = np.random.RandomState(seed)
    states = _moving_states(seed)
    for _ in range(40):
        states = kalman.predict(states, rng.uniform(0.001, 0.5), NOISE)
        rows = np.flatnonzero(rng.random_sample(5) < 0.6)
        seen = kalman.boxes_of(states)[rows] + rng.normal(0, 3, (len(rows), 4))
        states = kalman.correct(states, rows, seen)
        covariance = states.covariance
        np.testing.assert_allclose(covariance, covariance.transpose(0, 2, 1), rtol=1e-9)
        assert np.linalg.eigvalsh(covariance).min() > 0


def test_no_boxes() -> None:
    states = kalman.start(np.zeros((0, 4)), NOISE)

    states = kalman.predict(states, 0.1, NOISE)
    states = kalman.correct(states, np.zeros(0, dtype=int), np.zeros((0, 4)))

    assert kalman.boxes_of(states).shape == (0, 4)
    assert states.covariance.shape == (0, 2, 2)


def _follow(boxes: np.ndarray) -> States:
    """Run the filter over frames of boxes (frames, n, 4), all seen every time."""
    rows = np.arange(boxes.shape[1])
    states = kalman.start(boxes[0], NOISE)
    for frame in boxes[1:]:
        states = kalman.predict(states, 0.1, NOISE)
        states = kalman.correct(states, rows, frame)
    return states


def _corners_as_state(boxes: np.ndarray) -> np.ndarray:
    """Return fake boxes whose centre and size are the four corners of `boxes`.

    Fed with them, the filter keeps y1, x1, y2, x2 as its state.
    """
    centre, size = boxes[..., :2], boxes[..., 2:]
    return np.concatenate([centre - size / 2, centre + size / 2], axis=-1)


def _noisy_frames() -> np.ndarray:
    rng = np.random.RandomState(3)
    boxes = _random_boxes(rng, 4)
    frames = [boxes + 5 * step + rng.normal(0, 4, boxes.shape) for step in range(20)]
    return np.array(frames)


def test_the_choice_of_the_state_changes_no_box() -> None:
    """Corners, or centre and size: with the same noise on every part, one filter."""
    frames = _noisy_frames()

    centred = kalman.boxes_of(_follow(frames))
    cornered = _follow(_corners_as_state(frames)).mean[:, :4]

    np.testing.assert_allclose(centred, cornered)


def _whole_filter(frames: np.ndarray, seen: np.ndarray, dt: float) -> np.ndarray:
    """Follow one box with the 8x8 matrices of the textbook; return the last mean.

    `frames` are centres and sizes; `seen` tells on which of them the box was found.
    """
    transition = np.kron([[1, dt], [0, 1]], EVERY_PART)
    kick = NOISE.acceleration**2 * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
    noise = np.kron(kick + np.diag([NOISE.drift**2 * dt, 0]), EVERY_PART)
    measure = np.eye(4, 8)
    mean = np.concatenate([frames[0], np.zeros(4)])
    covariance = np.diag([1.0] * 4 + [NOISE.initial_speed**2] * 4)
    for frame, found in zip(frames[1:], seen[1:], strict=True):
        mean = transition @ mean
        covariance = transition @ covariance @ transition.T + noise
        if found:
            total = measure @ covariance @ measure.T + np.eye(4)
            gain = covariance @ measure.T @ np.linalg.inv(total)
            mean = mean + gain @ (frame - measure @ mean)
            covariance = (np.eye(8) - gain @ measure) @ covariance
    return mean


@pytest.mark.parametrize("seed", range(5))
def test_the_state_is_that_of_the_filter_with_the_whole_matrices(seed: int) -> None:
    rng = np.random.RandomState(seed)
    path = np.array([300.0, 400, 90, 60]) + rng.normal(0, 2, (60, 4)).cumsum(axis=0)
    seen = rng.random_sample(60) < 0.7
    states = kalman.start(_corners_as_state(path[:1]), NOISE)
    for frame, found in zip(path[1:, None], seen[1:], strict=True):
        states = kalman.predict(states, 0.04, NOISE)
        rows = np.arange(int(found))
        states = kalman.correct(states, rows, _corners_as_state(frame)[rows])

    expected = _whole_filter(path, seen, 0.04)

    np.testing.assert_allclose(states.mean[0], expected, rtol=1e-9, atol=1e-9)
