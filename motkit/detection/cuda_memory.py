"""GPU memory and pinned host memory that are freed together."""

import ctypes
import weakref
from typing import Any

import numpy as np
from cuda.bindings import runtime as cuda

from motkit.detection.cuda_status import checked


def _free(blocks: list[tuple[Any, int]]) -> None:
    while blocks:
        free, pointer = blocks.pop()
        free(pointer)


class CudaMemory:
    """Blocks of GPU memory and of pinned host memory that are freed together.

    They are freed when this is collected, or by `free`. Nothing on a stream may
    still be working on them then.
    """

    def __init__(self) -> None:
        self._blocks: list[tuple[Any, int]] = []
        self.free = weakref.finalize(self, _free, self._blocks)

    def on_gpu(self, size: int) -> int:
        """Return the address of `size` bytes on the GPU."""
        pointer = int(checked(cuda.cudaMalloc(size)))
        self._blocks.append((cuda.cudaFree, pointer))
        return pointer

    def upload(self, array: np.ndarray) -> int:
        """Return a copy of `array` on the GPU."""
        pointer = self.on_gpu(array.nbytes)
        checked(
            cuda.cudaMemcpy(
                pointer,
                array.ctypes.data,
                array.nbytes,
                cuda.cudaMemcpyKind.cudaMemcpyHostToDevice,
            )
        )
        return pointer

    def pinned(
        self, shape: tuple[int, ...], kind: np.dtype | type = np.uint8
    ) -> np.ndarray:
        """Return an array in pinned host memory."""
        size = int(np.prod(shape)) * np.dtype(kind).itemsize
        pointer = int(checked(cuda.cudaHostAlloc(size, cuda.cudaHostAllocDefault)))
        self._blocks.append((cuda.cudaFreeHost, pointer))
        block = (ctypes.c_uint8 * size).from_address(pointer)
        return np.ctypeslib.as_array(block).view(kind).reshape(shape)
