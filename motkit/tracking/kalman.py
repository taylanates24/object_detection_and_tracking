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

The four parts start equally uncertain, get the same noise and are always measured
together. So the 8x8 covariance of a box would hold one 2x2 matrix, of a part and its
velocity, four times and zeros between the parts. Only that matrix is kept, and the
matrix products of the filter are written out for it.
"""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

MIN_SIZE = 1.0  # pixels; a predicted box is never lower or thinner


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
    # (n, 2, 2), of every part and its velocity, in units of the measurement variance
    covariance: np.ndarray


def _centre_and_size(boxes: np.ndarray) -> np.ndarray:
    size = boxes[:, 2:] - boxes[:, :2]
    return np.hstack([boxes[:, :2] + size / 2, size])


def boxes_of(states: States) -> np.ndarray:
    """Return the boxes (n, 4) of the states."""
    centre, size = states.mean[:, 0:2], states.mean[:, 2:4]
    return np.hstack([centre - size / 2, centre + size / 2])


def start(boxes: np.ndarray, noise: MotionNoise) -> States:
    """Return the states of boxes seen for the first time, with unknown velocity."""
    measured = _centre_and_size(boxes)
    mean = np.hstack([measured, np.zeros_like(measured)])
    first = np.diag([1.0, noise.initial_speed**2])
    return States(mean, np.tile(first, (len(boxes), 1, 1)))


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
    return np.array([[position, cross], [cross, intensity * dt]])


def _stop_at_min_size(mean: np.ndarray) -> np.ndarray:
    """Keep height and width at MIN_SIZE or more, and stop them shrinking there."""
    mean = mean.copy()
    small = mean[:, 2:4] < MIN_SIZE
    mean[:, 2:4][small] = MIN_SIZE
    mean[:, 6:8][small] = 0
    return mean


def _moved_covariance(covariance: np.ndarray, dt: float) -> np.ndarray:
    """F P F' with F = [[1, dt], [0, 1]]: a part moves on by its velocity times dt."""
    position, cross, speed = (covariance[:, i, j] for i, j in ((0, 0), (0, 1), (1, 1)))
    moved_cross = cross + dt * speed
    moved = np.empty_like(covariance)
    moved[:, 0, 0] = position + dt * (cross + moved_cross)
    moved[:, 0, 1] = moved[:, 1, 0] = moved_cross
    moved[:, 1, 1] = speed
    return moved


def predict(states: States, dt: float, noise: MotionNoise) -> States:
    """Move every state dt seconds ahead."""
    mean = states.mean.copy()
    mean[:, :4] += dt * mean[:, 4:]
    covariance = _moved_covariance(states.covariance, dt) + _process_noise(dt, noise)
    return States(_stop_at_min_size(mean), covariance)


def _updated(states: States, boxes: np.ndarray) -> States:
    """The Kalman update of every state with its detected box.

    A detection shows the part and not its velocity: H = [1, 0]. So the innovation
    covariance S = H P H' + R is one number, and no equations have to be solved.
    """
    projected = states.covariance[:, 0]  # H P
    gain = projected / (projected[:, :1] + 1)  # K = P H' S^-1, and R is 1
    difference = _centre_and_size(boxes) - states.mean[:, :4]
    mean = states.mean + np.hstack([gain[:, :1] * difference, gain[:, 1:] * difference])
    covariance = states.covariance - gain[:, :, None] * projected[:, None]  # P - K H P
    return States(mean, covariance)


def correct(states: States, rows: np.ndarray, boxes: np.ndarray) -> States:
    """Update the states in `rows` with the boxes detected for them, in that order."""
    updated = _updated(States(*(part[rows] for part in states)), boxes)
    result = States(*(part.copy() for part in states))
    for part, new in zip(result, updated, strict=True):
        part[rows] = new
    return result
