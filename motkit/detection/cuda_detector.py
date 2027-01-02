"""A detector of a TensorRT engine that prepares the input of the model on the GPU.

The picture goes to the GPU once, as it is; the resize and the rest of
`motkit.detection.preprocess` are done there, and the engine runs on the result, all
on the stream of the engine. The input is the one of the CPU bit by bit, so the
detections are the same as those of `ModelDetector`.

From the second picture of a size on, all of this work, from the copy of the picture
to the GPU to the copies of the outputs back, is a CUDA graph
(`motkit.detection.cuda_graph`) that is launched as one piece. A picture of another
size is run step by step, and the graph is captured again if the next one has its size.

`CudaDetector.start` queues the work of a picture and returns, so the host can do
something else until it asks for the detections. There is memory for one picture:
starting on the next one first waits for the outputs of the one before.
"""

import logging
from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING, Protocol

import numpy as np

from motkit.detection.detector import Engine, ModelDetector, Outputs, batch_hint
from motkit.detection.model import ModelSpec
from motkit.detection.preprocess import Scale
from motkit.tracking import Detections

if TYPE_CHECKING:  # both need the CUDA packages
    from motkit.detection.cuda_graph import CudaGraph

log = logging.getLogger(__name__)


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

    def copy_out(self) -> None:
        """Queue the copies of the outputs to the host; do not wait."""

    def wait(self) -> None:
        """Wait until the GPU has done everything that was queued."""

    def fetch(self) -> tuple[np.ndarray, np.ndarray]:
        """Return `boxes` and `scores` as `copy_out` brought them, in new arrays."""


class Started:
    """Finds the objects in one image, on which a `CudaDetector` has started.

    The outputs of the model are taken from the engine once: when they are asked for
    here, or when the detector starts on another image, whichever is first.
    """

    def __init__(
        self,
        image: np.ndarray,
        take: Callable[[], Outputs],
        find: Callable[..., Detections],
    ) -> None:
        self._image, self._take, self._find = image, take, find
        self._outputs: Outputs | Exception | None = None

    def outputs(self) -> Outputs:
        """Return the outputs of the model; wait for them if they are not there yet.

        If the run failed, its error is raised every time.
        """
        if self._outputs is None:
            try:
                self._outputs = self._take()
            except Exception as error:
                self._outputs = error
        if isinstance(self._outputs, Exception):
            raise self._outputs
        return self._outputs

    def detect(self, image: np.ndarray) -> Detections:
        """Return the detections in `image`, the one that this was started on."""
        if image is not self._image:
            raise ValueError("The detector was started on another image.")
        return self._find(*self.outputs())


class CudaDetector(ModelDetector):
    """A `ModelDetector` whose images are prepared on the GPU."""

    def __init__(
        self,
        model: ModelSpec,
        engine: GpuEngine,
        score_thr: float,
        several_classes: bool = False,
        graph: bool = True,
    ) -> None:
        """Make a detector of a model and compile the kernel that prepares its input.

        Args:
            model: A model for which `motkit.detection.resample.runs_on_gpu` is true.
            engine: An engine of the model, with a float32 input of its size.
            score_thr: A detection needs a score above this.
            several_classes: As in `ModelDetector`.
            graph: Run pictures of one size from a CUDA graph. The outputs are the
                same without it; it is for tests and measurements.
        """
        super().__init__(model, engine, score_thr, several_classes)
        expected = (1, 3, model.height, model.width)
        if engine.input_shape != expected or engine.input_type != np.float32:
            raise SystemExit(
                f"The input is made on the GPU as float32 of shape {expected}; the "
                f"engine takes {engine.input_type} of shape {engine.input_shape}."
                + batch_hint(engine.input_shape)
            )
        from motkit.detection.cuda_preprocess import CudaPreprocessor  # needs a GPU

        self._gpu_engine = engine
        self._preprocessor = CudaPreprocessor(
            model, engine.stream, engine.input_address
        )
        self._capturing = graph
        self._graph: CudaGraph | None = None  # of pictures of `_shape`
        self._shape: tuple[int, ...] | None = None  # of the picture before
        self._running: Started | None = None  # its outputs are not taken yet

    @property
    def on_graph(self) -> bool:
        """Whether the last picture was run from a CUDA graph."""
        return self._graph is not None

    def start(self, image: np.ndarray) -> Started:
        """Queue the work on `image` and return what gives its detections.

        `image` is copied before the call returns, so it may be drawn on after it.
        The outputs of the image before are taken first, so its detections can still
        be asked for later; an error of its run is raised here too.
        """
        self.wait()  # the work below uses the same memory
        shape = np.shape(image)
        if shape != self._shape:
            # the graph goes before the memory that it works on is freed
            self._graph, self._shape = None, None
        elif self._graph is None and self._capturing:
            self._graph = self._capture()
        scale = self._prepare(image)
        self._submit()
        self._shape = shape
        self._running = Started(image, partial(self._collect, scale), self._found)
        return self._running

    def wait(self) -> None:
        """Wait until nothing that was started is still running."""
        if self._running is not None:
            self._running.outputs()

    def _run_model(self, image: np.ndarray) -> Outputs:
        """Return `boxes` and `scores` of the model for `image`, and its scale there."""
        return self.start(image).outputs()

    def _prepare(self, image: np.ndarray) -> Scale:
        """Do what the host does before the engine runs on `image`."""
        if self._graph is None:
            return self._preprocessor.submit(image)  # queued, not waited for
        return self._preprocessor.stage(image)  # the graph sends it

    def _submit(self) -> None:
        """Queue the run of the engine on what `_prepare` left; do not wait."""
        if self._graph is None:
            self._gpu_engine.submit()
            self._gpu_engine.copy_out()
        else:
            self._graph.launch()

    def _collect(self, scale: Scale) -> Outputs:
        """Wait for the run that `_submit` queued and return its outputs."""
        try:
            self._gpu_engine.wait()
        finally:
            self._running = None
        boxes, scores = self._gpu_engine.fetch()
        return boxes, scores, scale

    def _queue(self) -> None:
        """Queue all the work of a frame on the GPU; what a graph holds."""
        self._preprocessor.queue()
        self._gpu_engine.submit()
        self._gpu_engine.copy_out()

    def _capture(self) -> "CudaGraph | None":
        """Return the graph of the work for pictures of the size of the last one.

        If it cannot be captured, say so once and go on without graphs; the outputs
        are the same.
        """
        from motkit.detection.cuda_graph import CudaGraph  # needs a GPU

        try:
            return CudaGraph(
                self._gpu_engine.stream,
                self._queue,
                uses=(self._gpu_engine, self._preprocessor),
            )
        except RuntimeError as error:
            log.warning(
                "the work of a frame cannot be captured in a CUDA graph, so it is "
                "queued step by step: %s",
                error,
            )
            self._capturing = False
            return None
