"""Capture work of the GPU on a stream as a CUDA graph, to queue it again in one piece.

A graph holds the operations with their addresses and arguments as they were when it
was captured, so it is right only while those stay. One call queues all of it, where
the work itself takes a call of the runtime for every copy and kernel.
"""

import weakref
from collections.abc import Callable
from typing import Any

from cuda.bindings import runtime as cuda

from motkit.detection.cuda_status import checked

# what TensorRT does in its example of the capture of an engine
CAPTURE = cuda.cudaStreamCaptureMode.cudaStreamCaptureModeGlobal


def _destroy(instance: Any, graph: Any) -> None:
    cuda.cudaGraphExecDestroy(instance)
    cuda.cudaGraphDestroy(graph)


def _capture(stream: Any, work: Callable[[], None]) -> Any:
    """Return the graph of what `work` queues on the stream; nothing of it runs."""
    checked(cuda.cudaStreamBeginCapture(stream, CAPTURE))
    completed = False
    try:
        work()
        completed = True
    finally:
        # also after an error: the stream has to leave the capture
        status, graph = cuda.cudaStreamEndCapture(stream)
        if graph and not (completed and status == cuda.cudaError_t.cudaSuccess):
            cuda.cudaGraphDestroy(graph)
    checked(status)
    return graph


class CudaGraph:
    """What one call of `work` queues on a stream, to be queued again by `launch`."""

    def __init__(
        self, stream: int, work: Callable[[], None], uses: tuple[object, ...] = ()
    ) -> None:
        """Capture `work` without running it.

        Args:
            stream: The `cudaStream_t` on which `work` queues and `launch` will.
            work: Queues GPU work on the stream and does nothing that waits for it.
            uses: What holds the memory that the work runs on. It is kept as long as
                the graph is.

        Raises:
            RuntimeError: The work cannot be captured. The stream is left usable.
        """
        self._stream = stream
        self._uses = uses
        graph = _capture(stream, work)
        try:
            instance = checked(cuda.cudaGraphInstantiate(graph, 0))
        except RuntimeError:
            cuda.cudaGraphDestroy(graph)
            raise
        self._instance = instance
        weakref.finalize(self, _destroy, instance, graph)

    def launch(self) -> None:
        """Queue the work on the stream; do not wait for it."""
        checked(cuda.cudaGraphLaunch(self._instance, self._stream))
