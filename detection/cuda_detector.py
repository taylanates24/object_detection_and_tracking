"""A detector of a TensorRT engine that prepares the input of the model on the GPU.

The picture goes to the GPU once, as it is; the resize and the rest of
`detection.preprocess` are done there, and the engine runs on the result, all on the
stream of the engine. The input is the one of the CPU bit by bit, so the detections
are the same as those of `ModelDetector`.
"""

from typing import Protocol

import numpy as np

from detection.detector import Engine, ModelDetector
from detection.model import ModelSpec
from detection.preprocess import Scale


class GpuEngine(Engine, Protocol):
    """An `Engine` whose input can be written on the GPU, as `TrtEngine`."""

    @property
    def input_shape(self) -> tuple[int, ...]:
        """The shape of the input."""

    @property
    def input_type(self) -> np.dtype:
        """The type of the input."""

    @property
    def stream(self) -> int:
        """The `cudaStream_t` on which the engine runs."""

    @property
    def input_address(self) -> int:
        """The GPU memory of the input."""

    def submit(self) -> None:
        """Queue one run on what the input holds; do not wait."""

    def read(self) -> tuple[np.ndarray, np.ndarray]:
        """Wait for the last run and return `boxes` and `scores`."""


class CudaDetector(ModelDetector):
    """A `ModelDetector` whose images are prepared on the GPU."""

    def __init__(
        self,
        model: ModelSpec,
        engine: GpuEngine,
        score_thr: float,
        several_classes: bool = False,
    ) -> None:
        """Make a detector of a model and compile the kernel that prepares its input.

        Args:
            model: A model for which `detection.resample.runs_on_gpu` is true.
            engine: An engine of the model, with a float32 input of its size.
            score_thr: A detection needs a score above this.
            several_classes: As in `ModelDetector`.
        """
        super().__init__(model, engine, score_thr, several_classes)
        expected = (1, 3, model.height, model.width)
        if engine.input_shape != expected or engine.input_type != np.float32:
            raise SystemExit(
                f"The input is made on the GPU as float32 of shape {expected}; the "
                f"engine takes {engine.input_type} of shape {engine.input_shape}."
            )
        from detection.cuda_preprocess import CudaPreprocessor  # needs a GPU

        self._gpu_engine = engine
        self._preprocessor = CudaPreprocessor(
            model, engine.stream, engine.input_address
        )

    def _run_model(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray, Scale]:
        """Return `boxes` and `scores` of the model for `image`, and its scale there."""
        scale = self._preprocessor.submit(image)  # queued, not waited for
        self._gpu_engine.submit()
        boxes, scores = self._gpu_engine.read()
        return boxes, scores, scale
