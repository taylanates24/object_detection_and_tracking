"""Run a TensorRT engine of an exported model on an NVIDIA GPU.

An engine file holds GPU code that is run as it is, so load only the engines you built
yourself, with `export.build_engine`.
"""

import weakref
from pathlib import Path
from typing import Any

import numpy as np
import tensorrt as trt
from cuda.bindings import runtime as cuda

from motkit.detection.cuda_memory import CudaMemory
from motkit.detection.cuda_status import checked as _checked

INPUT = "images"
OUTPUTS = ("boxes", "scores")


def _destroy(stream: Any) -> None:
    cuda.cudaStreamSynchronize(stream)  # its memory is freed after it
    cuda.cudaStreamDestroy(stream)


def _load(path: str) -> Any:
    """Return the engine in the file, or stop with the reason it cannot be run."""
    try:
        data = Path(path).read_bytes()
    except OSError as error:
        raise SystemExit(f"{path}: {error.strerror}") from error
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(data)
    if engine is None:
        raise SystemExit(
            f"{path}: TensorRT cannot load this engine. Build it with "
            "export.build_engine, with this version of TensorRT and on this GPU."
        )
    names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
    if sorted(names) != sorted((INPUT, *OUTPUTS)):
        raise SystemExit(
            f"{path}: the engine has the tensors {', '.join(names)}; it must have "
            f"{INPUT}, {' and '.join(OUTPUTS)}."
        )
    return engine


class TrtEngine:
    """An `Engine` of `motkit.detection.detector` for a TensorRT engine file.

    The GPU memory of the input and the outputs, and the pinned host memory that the
    outputs are copied into, are reserved once, when the engine is loaded.
    """

    def __init__(self, path: str) -> None:
        self._engine = _load(path)
        self._context = self._engine.create_execution_context()
        if self._context is None:
            raise RuntimeError("TensorRT cannot make room for the engine on the GPU.")
        self._stream = _checked(cuda.cudaStreamCreate())
        self._shapes: dict[str, tuple[int, ...]] = {}
        self._types: dict[str, np.dtype] = {}
        self._buffers: dict[str, int] = {}
        self._memory = CudaMemory()
        for name in (INPUT, *OUTPUTS):
            shape = tuple(self._engine.get_tensor_shape(name))
            kind = np.dtype(trt.nptype(self._engine.get_tensor_dtype(name)))
            buffer = self._memory.on_gpu(int(np.prod(shape)) * kind.itemsize)
            if not self._context.set_tensor_address(name, buffer):
                raise RuntimeError(f"TensorRT refuses the memory of {name}.")
            self._shapes[name], self._types[name] = shape, kind
            self._buffers[name] = buffer
        self._results = {  # where the outputs are copied to
            name: self._memory.pinned(self._shapes[name], self._types[name])
            for name in OUTPUTS
        }
        weakref.finalize(self, _destroy, self._stream)

    @property
    def input_shape(self) -> tuple[int, ...]:
        """The shape of `images` that the engine takes."""
        return self._shapes[INPUT]

    @property
    def classes(self) -> int:
        """The number of scores that the engine gives for a box."""
        return self._shapes["scores"][-1]

    @property
    def input_type(self) -> np.dtype:
        """The type of `images` that the engine takes."""
        return self._types[INPUT]

    # For work on the GPU that writes the input itself, on the stream of the engine.

    @property
    def stream(self) -> int:
        """The `cudaStream_t` on which the engine runs; it lives as long as this."""
        return int(self._stream)

    @property
    def input_address(self) -> int:
        """The GPU memory of `images`: what is there is what `submit` runs on."""
        return self._buffers[INPUT]

    def __call__(self, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return `boxes` (1, n, 4) and `scores` (1, n, classes) for `images`."""
        images = self._as_input(images)  # kept until the stream has read it
        self._copy_in(images)
        self.submit()
        self.copy_out()
        self.wait()
        return self.fetch()

    # The parts of a call, each on its own, so that a run of the engine can be timed
    # without the copies.

    def send(self, images: np.ndarray) -> None:
        """Copy `images` into the input on the GPU and wait until they are there."""
        images = self._as_input(images)
        self._copy_in(images)
        self.wait()

    def submit(self) -> None:
        """Queue one run of the engine on what its input holds; do not wait."""
        if not self._context.execute_async_v3(int(self._stream)):
            raise RuntimeError("TensorRT could not run the engine.")

    def wait(self) -> None:
        """Wait until the GPU has done everything that was queued."""
        _checked(cuda.cudaStreamSynchronize(self._stream))

    def copy_out(self) -> None:
        """Queue the copies of the outputs to the host; do not wait."""
        for name in OUTPUTS:
            self._copy_out(name)

    def fetch(self) -> tuple[np.ndarray, np.ndarray]:
        """Return `boxes` and `scores` as `copy_out` brought them.

        The stream has to be waited for first. The arrays are new: they keep their
        values when the engine runs again.
        """
        boxes, scores = (self._results[name].copy() for name in OUTPUTS)
        return boxes, scores

    def read(self) -> tuple[np.ndarray, np.ndarray]:
        """Return `boxes` and `scores` as the last run of the engine left them."""
        self.copy_out()
        self.wait()
        return self.fetch()

    def _as_input(self, images: np.ndarray) -> np.ndarray:
        """Return `images` as one block of memory of the type the engine takes."""
        if images.shape != self.input_shape:
            raise ValueError(
                f"The engine takes images of shape {self.input_shape}, not "
                f"{images.shape}."
            )
        return np.ascontiguousarray(images, self._types[INPUT])

    def _copy_in(self, images: np.ndarray) -> None:
        _checked(
            cuda.cudaMemcpyAsync(
                self._buffers[INPUT],
                images.ctypes.data,
                images.nbytes,
                cuda.cudaMemcpyKind.cudaMemcpyHostToDevice,
                self._stream,
            )
        )

    def _copy_out(self, name: str) -> None:
        result = self._results[name]
        _checked(
            cuda.cudaMemcpyAsync(
                result.ctypes.data,
                self._buffers[name],
                result.nbytes,
                cuda.cudaMemcpyKind.cudaMemcpyDeviceToHost,
                self._stream,
            )
        )
