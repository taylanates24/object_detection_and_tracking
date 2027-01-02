"""A tracker for the boxes of an object detector. Boxes are y1, x1, y2, x2."""

from motkit.tracking.kalman import MotionNoise
from motkit.tracking.tracker import Detections, Tracker, TrackerConfig, Tracks

__all__ = ["Detections", "MotionNoise", "Tracker", "TrackerConfig", "Tracks"]
