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

INPUT = "images"
OUTPUTS = ("boxes", "scores")


def _checked(result: Any) -> Any:
    """Stop on a CUDA error; return what the call gives besides its status."""
    status, *values = result if isinstance(result, tuple) else (result,)
    if status != cuda.cudaError_t.cudaSuccess:
        raise RuntimeError(f"CUDA failed: {status.name}")
    return values[0] if values else None


def _free(stream: Any, buffers: list[Any]) -> None:
    for buffer in buffers:
        cuda.cudaFree(buffer)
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
    """An `Engine` of `detection.detector` for a TensorRT engine file.

    The GPU memory of the input and the outputs is reserved once, when the engine is
    loaded.
    """

    def __init__(self, path: str) -> None:
        self._engine = _load(path)
        self._context = self._engine.create_execution_context()
        if self._context is None:
            raise RuntimeError("TensorRT cannot make room for the engine on the GPU.")
        self._stream = _checked(cuda.cudaStreamCreate())
        self._shapes: dict[str, tuple[int, ...]] = {}
        self._types: dict[str, np.dtype] = {}
        self._buffers: dict[str, Any] = {}
        for name in (INPUT, *OUTPUTS):
            shape = tuple(self._engine.get_tensor_shape(name))
            kind = np.dtype(trt.nptype(self._engine.get_tensor_dtype(name)))
            buffer = _checked(cuda.cudaMalloc(int(np.prod(shape)) * kind.itemsize))
            if not self._context.set_tensor_address(name, int(buffer)):
                raise RuntimeError(f"TensorRT refuses the memory of {name}.")
            self._shapes[name], self._types[name] = shape, kind
            self._buffers[name] = buffer
        weakref.finalize(self, _free, self._stream, list(self._buffers.values()))

    @property
    def input_shape(self) -> tuple[int, ...]:
        """The shape of `images` that the engine takes."""
        return self._shapes[INPUT]

    @property
    def classes(self) -> int:
        """The number of scores that the engine gives for a box."""
        return self._shapes["scores"][-1]

    def __call__(self, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return `boxes` (1, n, 4) and `scores` (1, n, classes) for `images`."""
        if images.shape != self.input_shape:
            raise ValueError(
                f"The engine takes images of shape {self.input_shape}, not "
                f"{images.shape}."
            )
        images = np.ascontiguousarray(images, self._types[INPUT])
        _checked(
            cuda.cudaMemcpyAsync(
                self._buffers[INPUT],
                images.ctypes.data,
                images.nbytes,
                cuda.cudaMemcpyKind.cudaMemcpyHostToDevice,
                self._stream,
            )
        )
        if not self._context.execute_async_v3(int(self._stream)):
            raise RuntimeError("TensorRT could not run the engine.")
        boxes, scores = (self._read(name) for name in OUTPUTS)
        _checked(cuda.cudaStreamSynchronize(self._stream))
        return boxes, scores

    def _read(self, name: str) -> np.ndarray:
        """Return a new array that the output is copied into on the stream."""
        result = np.empty(self._shapes[name], self._types[name])
        _checked(
            cuda.cudaMemcpyAsync(
                result.ctypes.data,
                self._buffers[name],
                result.nbytes,
                cuda.cudaMemcpyKind.cudaMemcpyDeviceToHost,
                self._stream,
            )
        )
        return result
