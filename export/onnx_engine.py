"""Run an exported model with ONNX Runtime on the CPU, for checks and measurements."""

import numpy as np
import onnxruntime


class OnnxEngine:
    """An `Engine` of `motkit.detection.detector` for an ONNX file."""

    def __init__(self, path: str) -> None:
        self._session = onnxruntime.InferenceSession(
            path, providers=["CPUExecutionProvider"]
        )

    def __call__(self, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return `boxes` (1, n, 4) and `scores` (1, n, classes) for `images`."""
        boxes, scores = self._session.run(["boxes", "scores"], {"images": images})
        return boxes, scores
