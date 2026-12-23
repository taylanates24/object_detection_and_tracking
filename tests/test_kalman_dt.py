import numpy as np

from tracker import Tracker


def test_time_step_scales_motion_and_noise() -> None:
    tracker = Tracker(dt=2.0)
    tracker.x_state = np.array([[10.0, 3.0] * 4]).T
    tracker.P = np.zeros((8, 8))
    tracker.predict_only()
    assert tracker.x_state[:2, 0].tolist() == [16, 3]
    assert tracker.P[:2, :2].tolist() == [[4.0, 4.0], [4.0, 4.0]]
