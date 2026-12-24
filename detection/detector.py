"""A detector made of the definition file of a model and an engine that runs it."""

from typing import Protocol

import numpy as np

from detection.model import ModelSpec
from detection.postprocess import postprocess
from detection.preprocess import preprocess
from tracking import Detections


class Engine(Protocol):
    """Runs one exported model."""

    def __call__(self, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Run the model on `images` (1, 3, height, width).

        Returns `boxes` (1, n, 4), x1, y1, x2, y2 in the pixels of the input, and
        `scores` (1, n, classes).
        """


class ModelDetector:
    """Finds the objects in an image; a `Detector` of the program."""

    def __init__(self, model: ModelSpec, engine: Engine, score_thr: float) -> None:
        """Make a detector of a model.

        Args:
            model: What the definition file of the model says.
            engine: Runs the model.
            score_thr: A box needs a best score above this.
        """
        self.class_names = model.classes
        self._model = model
        self._engine = engine
        self._score_thr = score_thr

    def detect(self, image: np.ndarray) -> Detections:
        """Return boxes as y1, x1, y2, x2 in pixels, with their scores and labels."""
        images, scale = preprocess(image, self._model)
        boxes, scores = self._engine(images)
        if scores.shape[-1] != len(self.class_names):
            raise ValueError(
                f"The model gives {scores.shape[-1]} scores for a box and its "
                f"definition file names {len(self.class_names)} classes."
            )
        return postprocess(
            boxes[0], scores[0], scale, self._score_thr, self._model.nms_iou
        )
