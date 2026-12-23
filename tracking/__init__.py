"""A tracker for the boxes of an object detector. Boxes are y1, x1, y2, x2."""

from tracking.kalman import MotionNoise

__all__ = ["MotionNoise"]
