"""A detector made of the definition file of a model and an engine that runs it."""

from typing import Protocol

import numpy as np

from motkit.detection.model import ModelSpec
from motkit.detection.postprocess import Selection, postprocess
from motkit.detection.preprocess import Scale, preprocess
from motkit.tracking import Detections

Outputs = tuple[np.ndarray, np.ndarray, Scale]  # boxes, scores, scale of the image


class Engine(Protocol):
    """Runs one exported model."""

    def __call__(self, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Run the model on `images` (1, 3, height, width).

        Returns `boxes` (1, n, 4), x1, y1, x2, y2 in the pixels of the input, and
        `scores` (1, n, classes).
        """


def batch_hint(shape: tuple[int, ...]) -> str:
    """Return what to add to the refusal of an engine whose input is of this shape."""
    if not shape or shape[0] == 1:
        return ""
    return " An engine of a batch of images runs in the C++ version only."


class ModelDetector:
    """Finds the objects in an image; a `Detector` of the program."""

    def __init__(
        self,
        model: ModelSpec,
        engine: Engine,
        score_thr: float,
        several_classes: bool = False,
    ) -> None:
        """Make a detector of a model.

        Args:
            model: What the definition file of the model says.
            engine: Runs the model.
            score_thr: A detection needs a score above this.
            several_classes: A box may be a detection of every class whose score is
                above the threshold, not of its best one only.
        """
        self.class_names = model.classes
        self._model = model
        self._engine = engine
        self._selection = Selection(score_thr, model.nms_iou, several_classes)

    def detect(self, image: np.ndarray) -> Detections:
        """Return boxes as y1, x1, y2, x2 in pixels, with their scores and labels."""
        return self._found(*self._run_model(image))

    def _found(self, boxes: np.ndarray, scores: np.ndarray, scale: Scale) -> Detections:
        """Return the detections in the outputs of the model for one image."""
        if scores.shape[-1] != len(self.class_names):
            raise ValueError(
                f"The model gives {scores.shape[-1]} scores for a box and its "
                f"definition file names {len(self.class_names)} classes."
            )
        return postprocess(boxes[0], scores[0], scale, self._selection)

    def _run_model(self, image: np.ndarray) -> Outputs:
        """Return `boxes` and `scores` of the model for `image`, and its scale there.

        This is all of `detect` that depends on where the input of the model is
        prepared: here on the CPU.
        """
        images, scale = preprocess(image, self._model)
        boxes, scores = self._engine(images)
        return boxes, scores, scale
