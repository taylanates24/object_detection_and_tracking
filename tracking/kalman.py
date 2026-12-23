"""A constant velocity Kalman filter for many boxes at once.

A box is y1, x1, y2, x2 in pixels. Its state is the centre, the size and their
velocities: cy, cx, h, w, vcy, vcx, vh, vw. Time is in seconds, and every array has
one row per box.

The state follows BoT-SORT (Aharon et al., arXiv:2206.14651, eq. 1) and the constant
velocity model follows SORT (Bewley et al., arXiv:1602.00763). The noise is constant
and the same for the four parts of a box: R is the identity, so the measurement noise
is the unit in which the rest is given. Noise relative to the box size, as in BoT-SORT
(eqs. 3 and 4), was tried and not taken: on the synthetic scenes it made no difference
to the total scores.
"""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

MIN_SIZE = 1.0  # pixels; a predicted box is never lower or thinner
MEASURE = np.eye(4, 8)  # H: a detection shows the centre and the size


@dataclass(frozen=True)
class MotionNoise:
    """What can change between two frames; time in seconds.

    Standard deviations as multiples of the measurement noise, the standard deviation
    of a detected cy, cx, h or w. What that is in pixels is not a setting: the
    covariance is used for the gain alone, and there it cancels.

    The values were chosen to make the next box on labelled paths of road users most
    likely, with noise relative to the box size and a measurement noise of 0.05 of it
    (the value of BoT-SORT, an assumption, not a fitted number). Choose them again for
    a real detector.
    """

    drift: float = 3.4  # random walk of the position, per second ** 0.5
    acceleration: float = 14.0  # white acceleration, per second ** 1.5
    initial_speed: float = 30.0  # spread of the unknown velocity, per second


class States(NamedTuple):
    """One row per box."""

    mean: np.ndarray  # (n, 8)
    covariance: np.ndarray  # (n, 8, 8), in units of the measurement variance


def _centre_and_size(boxes: np.ndarray) -> np.ndarray:
    size = boxes[:, 2:] - boxes[:, :2]
    return np.hstack([boxes[:, :2] + size / 2, size])


def boxes_of(states: States) -> np.ndarray:
    """Return the boxes (n, 4) of the states."""
    centre, size = states.mean[:, 0:2], states.mean[:, 2:4]
    return np.hstack([centre - size / 2, centre + size / 2])


def _every_part(matrix: np.ndarray) -> np.ndarray:
    """Turn a 2x2 matrix of a position and its velocity into the 8x8 one of a box."""
    blocks: np.ndarray = np.kron(matrix, np.eye(4))
    return blocks


def start(boxes: np.ndarray, noise: MotionNoise) -> States:
    """Return the states of boxes seen for the first time, with unknown velocity."""
    measured = _centre_and_size(boxes)
    mean = np.hstack([measured, np.zeros_like(measured)])
    first = _every_part(np.diag([1.0, noise.initial_speed**2]))
    return States(mean, np.tile(first, (len(boxes), 1, 1)))


def _transition(dt: float) -> np.ndarray:
    """F: every position moves on by its velocity times dt."""
    matrix = np.eye(8)
    matrix[:4, 4:] = dt * np.eye(4)
    return matrix


def _process_noise(dt: float, noise: MotionNoise) -> np.ndarray:
    """Q: what can change within dt.

    The acceleration is white noise of intensity q = acceleration ** 2. A kick at time
    t shifts the velocity by 1 and the final position by dt - t, so
    Q = q * integral over (0, dt) of [dt - t, 1]' [dt - t, 1]
      = q * [[dt^3 / 3, dt^2 / 2], [dt^2 / 2, dt]].
    The position also does a random walk, which adds drift ** 2 * dt.
    """
    intensity = noise.acceleration**2
    position = intensity * dt**3 / 3 + noise.drift**2 * dt
    cross = intensity * dt**2 / 2
    return _every_part(np.array([[position, cross], [cross, intensity * dt]]))


def _stop_at_min_size(mean: np.ndarray) -> np.ndarray:
    """Keep height and width at MIN_SIZE or more, and stop them shrinking there."""
    mean = mean.copy()
    small = mean[:, 2:4] < MIN_SIZE
    mean[:, 2:4][small] = MIN_SIZE
    mean[:, 6:8][small] = 0
    return mean


def predict(states: States, dt: float, noise: MotionNoise) -> States:
    """Move every state dt seconds ahead."""
    transition = _transition(dt)
    mean = _stop_at_min_size(states.mean @ transition.T)
    covariance = transition @ states.covariance @ transition.T
    return States(mean, covariance + _process_noise(dt, noise))


def _updated(states: States, boxes: np.ndarray) -> States:
    """The Kalman update of every state with its detected box."""
    projected = MEASURE @ states.covariance  # H P
    total = projected @ MEASURE.T + np.eye(4)  # S = H P H' + R, and R is the identity
    gain = np.linalg.solve(total, projected).transpose(0, 2, 1)  # K = P H' S^-1
    difference = _centre_and_size(boxes) - states.mean @ MEASURE.T
    mean = states.mean + (gain @ difference[:, :, None])[:, :, 0]
    covariance = states.covariance - gain @ projected  # (I - K H) P
    return States(mean, covariance)


def correct(states: States, rows: np.ndarray, boxes: np.ndarray) -> States:
    """Update the states in `rows` with the boxes detected for them, in that order."""
    updated = _updated(States(*(part[rows] for part in states)), boxes)
    result = States(*(part.copy() for part in states))
    for part, new in zip(result, updated, strict=True):
        part[rows] = new
    return result
