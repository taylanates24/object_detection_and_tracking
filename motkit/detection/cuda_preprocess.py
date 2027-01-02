"""Make the input of a model on the GPU, from a picture in the memory of the host.

The input is the one that `motkit.detection.preprocess` makes, bit by bit: the kernel
in `resize.cu` repeats the sums of Pillow with the weights of
`motkit.detection.resample`, and the values of the pixels come from a table computed as
on the CPU. The kernel is compiled with NVRTC when a `CudaPreprocessor` is made.
"""

import weakref
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from cuda.bindings import runtime as cuda
from cuda.core import Device, LaunchConfig, Program, ProgramOptions, Stream, launch
from cuda.pathfinder import load_nvidia_dynamic_lib

from motkit.detection.cuda_memory import CudaMemory
from motkit.detection.cuda_status import checked
from motkit.detection.model import ModelSpec
from motkit.detection.preprocess import Scale
from motkit.detection.resample import (
    PRECISION_BITS,
    check_image,
    runs_on_gpu,
    value_table,
    vertical_first,
    weight_table,
)

SOURCE = Path(__file__).with_name("resize.cu")
KERNEL = "resize_to_input"
THREADS = 256  # of a block


def compile_kernel(source: str) -> Any:
    """Return the kernel of `source`, compiled for the current GPU."""
    try:
        load_nvidia_dynamic_lib("nvrtc")
    except RuntimeError as error:
        raise SystemExit(
            f"The NVRTC compiler cannot be loaded: {error}\n"
            "Install the packages of requirements-tensorrt.txt."
        ) from error
    device = Device()
    device.set_current()
    options = ProgramOptions(
        arch=f"sm_{device.arch}",
        define_macro=("PRECISION_BITS", str(PRECISION_BITS)),
    )
    program = Program(source, "c++", options=options)
    return program.compile("cubin").get_kernel(KERNEL)


class _Size(NamedTuple):
    """What pictures of one size need."""

    shape: tuple[int, int]  # height, width
    staging: np.ndarray  # in pinned host memory, the picture that is sent
    picture: int  # on the GPU
    tables: tuple[int, ...]  # on the GPU: bounds and weights of x, then of y
    taps: tuple[int, int]  # of x, of y
    vertical_first: bool


class CudaPreprocessor:
    """Writes the input of a model into GPU memory, one picture after the other.

    The memory for a size of picture is reserved at the first picture of that size.
    """

    def __init__(self, model: ModelSpec, stream: int, destination: int) -> None:
        """Compile the kernel and copy the table of the pixel values to the GPU.

        Args:
            model: A model for which `motkit.detection.resample.runs_on_gpu` is true.
            stream: The `cudaStream_t` on which the work is queued. It must live as
                long as this object.
            destination: GPU memory for the input, (1, 3, model height, model
                width) float32.
        """
        if not runs_on_gpu(model):
            raise ValueError(
                "Only a resize with Pillow to the whole input is done on the GPU, "
                f"not resize: {model.resize} with resampling: {model.resampling}."
            )
        self._model = model
        self._kernel = compile_kernel(SOURCE.read_text())
        self._handle = stream
        self._stream = Stream.from_handle(int(stream))
        self._destination = int(destination)
        self._fixed = CudaMemory()
        self._values = self._fixed.upload(value_table(model.divide_by))
        self._copied = checked(cuda.cudaEventCreate())
        weakref.finalize(self, cuda.cudaEventDestroy, self._copied)
        self._memory = CudaMemory()
        self._size: _Size | None = None

    def submit(self, image: np.ndarray) -> Scale:
        """Queue the input of `image` on the stream; do not wait for it.

        `image` is copied before the call returns, so it may be changed after it.

        Args:
            image: (height, width, 3) uint8, blue first, as OpenCV reads it.

        Returns:
            The scale of the image in the input.
        """
        scale = self.stage(image)
        self.queue()
        # from here on the stream has read the staged picture when it gets here
        checked(cuda.cudaEventRecord(self._copied, self._handle))
        return scale

    # The two parts of `submit`: what the host does, and what is queued for the GPU.

    def stage(self, image: np.ndarray) -> Scale:
        """Copy `image` into pinned memory, from where `queue` sends it.

        Waits until what `submit` queued before has read the picture before. After
        work that `queue` alone queued, the caller has to wait for the stream.

        Returns:
            The scale of the image in the input.
        """
        check_image(image)
        height, width = image.shape[:2]
        size = self._size_of(height, width)
        # the picture before this one may still be on its way to the GPU
        checked(cuda.cudaEventSynchronize(self._copied))
        np.copyto(size.staging, image)
        return Scale(self._model.width / width, self._model.height / height)

    def queue(self) -> None:
        """Queue the copy of the staged picture to the GPU and the kernel.

        Nothing but work of the GPU on fixed addresses is queued, so a CUDA graph
        can capture it; it stays right for every picture of the size of the last one
        that was staged.
        """
        if self._size is None:
            raise RuntimeError("No picture was staged.")
        self._send(self._size)
        self._launch(self._size)

    def _send(self, size: _Size) -> None:
        """Queue the copy of the staged picture to the GPU."""
        checked(
            cuda.cudaMemcpyAsync(
                size.picture,
                size.staging.ctypes.data,
                size.staging.nbytes,
                cuda.cudaMemcpyKind.cudaMemcpyHostToDevice,
                self._handle,
            )
        )

    def _size_of(self, height: int, width: int) -> _Size:
        """Return the memory and the weights for pictures of this size."""
        if self._size is not None and self._size.shape == (height, width):
            return self._size
        checked(cuda.cudaStreamSynchronize(self._handle))  # nothing reads the old
        self._size = None
        self._memory.free()
        self._memory = memory = CudaMemory()
        x = weight_table(width, self._model.width)
        y = weight_table(height, self._model.height)
        tables = (x.bounds, x.weights, y.bounds, y.weights)
        self._size = _Size(
            (height, width),
            memory.pinned((height, width, 3)),
            memory.on_gpu(height * width * 3),
            tuple(memory.upload(table) for table in tables),
            (x.weights.shape[1], y.weights.shape[1]),
            vertical_first(height, width, self._model.height, self._model.width),
        )
        return self._size

    def _launch(self, size: _Size) -> None:
        model = self._model
        bounds_x, weights_x, bounds_y, weights_y = size.tables
        taps_x, taps_y = size.taps
        blocks = (model.height * model.width + THREADS - 1) // THREADS
        # a Python int is passed as a pointer, a NumPy int32 as an int
        launch(
            self._stream,
            LaunchConfig(grid=blocks, block=THREADS),
            self._kernel,
            size.picture,
            np.int32(1),  # one picture: only the C++ version runs batches
            np.int32(size.shape[0]),
            np.int32(size.shape[1]),
            bounds_x,
            weights_x,
            np.int32(taps_x),
            bounds_y,
            weights_y,
            np.int32(taps_y),
            np.int32(model.height),
            np.int32(model.width),
            np.int32(size.vertical_first),
            np.int32(model.channels == "rgb"),
            self._values,
            self._destination,
        )
