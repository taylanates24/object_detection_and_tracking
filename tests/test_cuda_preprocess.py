"""`motkit/detection/cuda_preprocess.py` against `preprocess.py`, on an NVIDIA GPU.

    python -m pytest -m gpu -rs

The kernel has to give the input of the CPU bit by bit. Needs the packages of
requirements-tensorrt.txt, but no model and no engine.
"""

import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

# TensorRT is installed on the GPU computer only. The CUDA packages alone do not say
# that: ModelOpt brings them into the export environment too.
pytest.importorskip("tensorrt")

from cuda.bindings import runtime as cuda  # noqa: E402
from cuda.core import Stream, host_launch  # noqa: E402

from motkit.detection import cuda_preprocess  # noqa: E402
from motkit.detection.cuda_preprocess import CudaPreprocessor, compile_kernel  # noqa: E402
from motkit.detection.cuda_status import checked  # noqa: E402
from motkit.detection.model import ModelSpec, read_model  # noqa: E402
from motkit.detection.preprocess import preprocess  # noqa: E402
from tests.golden.model import harness  # noqa: E402
from tests.resize_cases import SIZES, noise  # noqa: E402

pytestmark = pytest.mark.gpu

MODELS = Path(__file__).parents[1] / "models"
DFINE = read_model(str(MODELS / "dfine_s.yaml"))
WIDE = read_model(str(MODELS / "dfine_s_1280x736.yaml"))
# not a square, the other order of the channels and other values
OTHER = DFINE._replace(height=384, width=640, channels="bgr", divide_by=1)


@pytest.fixture(scope="module", autouse=True)
def _a_gpu() -> None:
    try:
        status, count = cuda.cudaGetDeviceCount()
    except RuntimeError as error:  # the CUDA runtime library is not there
        pytest.skip(f"no CUDA: {error}")
    if status != cuda.cudaError_t.cudaSuccess or not count:
        pytest.skip("no CUDA device")


class Input:
    """A preprocessor, with a stream and the GPU memory it writes the input into."""

    def __init__(self, model: ModelSpec) -> None:
        self.model = model
        self.array = np.empty((1, 3, model.height, model.width), np.float32)
        self.stream = checked(cuda.cudaStreamCreate())
        self.pointer = checked(cuda.cudaMalloc(self.array.nbytes))
        self.preprocessor = CudaPreprocessor(model, self.stream, self.pointer)

    def read(self) -> np.ndarray:
        """Return the input when all that was queued is done."""
        checked(
            cuda.cudaMemcpy(
                self.array.ctypes.data,
                self.pointer,
                self.array.nbytes,
                cuda.cudaMemcpyKind.cudaMemcpyDeviceToHost,
            )
        )
        return self.array

    def close(self) -> None:
        checked(cuda.cudaStreamSynchronize(self.stream))
        del self.preprocessor
        checked(cuda.cudaFree(self.pointer))
        checked(cuda.cudaStreamDestroy(self.stream))

    def check(self, image: np.ndarray) -> None:
        """Prepare `image` on the GPU and compare it with the CPU."""
        expected, expected_scale = preprocess(image, self.model)

        scale = self.preprocessor.submit(image)
        checked(cuda.cudaStreamSynchronize(self.stream))

        assert scale == expected_scale
        np.testing.assert_array_equal(self.read(), expected)


@pytest.fixture(scope="module")
def dfine() -> Iterator[Input]:
    made = Input(DFINE)
    yield made
    made.close()


@pytest.mark.parametrize("size", SIZES, ids=lambda size: f"{size[0]}x{size[1]}")
def test_the_input_is_the_one_of_the_cpu(dfine: Input, size: tuple[int, int]) -> None:
    dfine.check(noise(*size))


@pytest.mark.parametrize("model", [OTHER, WIDE], ids=["384x640", "736x1280"])
def test_the_input_of_a_model_that_is_not_a_square(model: ModelSpec) -> None:
    made = Input(model)
    for size in [(720, 1280), (1280, 720), (300, 1000), (1080, 1920)]:
        made.check(noise(*size))
    made.close()


def test_the_golden_pictures_and_frames(dfine: Input) -> None:
    for name in harness.picture_names():
        dfine.check(harness.read_picture(name))
    for frame in harness.frames():  # slices of a larger picture
        dfine.check(frame)


def test_a_slice_a_mirrored_and_a_broken_up_picture(dfine: Input) -> None:
    picture = noise(900, 1600)

    dfine.check(picture[100:820, 200:1480])
    dfine.check(picture[::-1, ::-1])
    dfine.check(picture[::2, ::3])


def test_the_size_of_the_pictures_can_change() -> None:
    made = Input(DFINE)
    for size in [(720, 1280), (1280, 720), (720, 1280), (360, 480), (1080, 1920)]:
        made.check(noise(*size))
    made.close()


def test_the_picture_may_be_changed_after_the_call(dfine: Input) -> None:
    picture = noise(720, 1280)
    expected, _ = preprocess(picture, DFINE)

    dfine.preprocessor.submit(picture)
    picture[...] = 0

    checked(cuda.cudaStreamSynchronize(dfine.stream))
    np.testing.assert_array_equal(dfine.read(), expected)


def test_a_second_picture_can_be_queued_at_once(dfine: Input) -> None:
    first, second = noise(2160, 3840, seed=1), noise(2160, 3840, seed=2)
    expected, _ = preprocess(second, DFINE)

    dfine.preprocessor.submit(first)
    dfine.preprocessor.submit(second)

    checked(cuda.cudaStreamSynchronize(dfine.stream))
    np.testing.assert_array_equal(dfine.read(), expected)


def test_a_picture_is_not_written_over_before_it_is_on_the_gpu(dfine: Input) -> None:
    first, second = noise(720, 1280, seed=1), noise(720, 1280, seed=2)
    expected, _ = preprocess(first, DFINE)
    kept = np.empty_like(expected)
    copy = checked(cuda.cudaMalloc(kept.nbytes))
    dfine.check(first)  # the memory for this size is there

    # the GPU is busy, so nothing of the next picture has left the host yet
    host_launch(Stream.from_handle(int(dfine.stream)), lambda: time.sleep(0.2))
    dfine.preprocessor.submit(first)
    kind = cuda.cudaMemcpyKind.cudaMemcpyDeviceToDevice
    checked(cuda.cudaMemcpyAsync(copy, dfine.pointer, kept.nbytes, kind, dfine.stream))
    dfine.preprocessor.submit(second)

    checked(cuda.cudaStreamSynchronize(dfine.stream))
    kind = cuda.cudaMemcpyKind.cudaMemcpyDeviceToHost
    checked(cuda.cudaMemcpy(kept.ctypes.data, copy, kept.nbytes, kind))
    checked(cuda.cudaFree(copy))
    np.testing.assert_array_equal(kept, expected)


def test_what_is_not_a_picture_is_refused(dfine: Input) -> None:
    with pytest.raises(ValueError, match="uint8"):
        dfine.preprocessor.submit(np.zeros((8, 8, 3), np.float32))


def test_a_model_of_another_resize_is_refused() -> None:
    yolox = read_model(str(MODELS / "yolox_x.yaml"))

    with pytest.raises(ValueError, match="letterbox"):
        CudaPreprocessor(yolox, stream=0, destination=0)


def test_a_missing_compiler_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(name: str) -> None:
        raise RuntimeError(f"no {name}")

    monkeypatch.setattr(cuda_preprocess, "load_nvidia_dynamic_lib", fail)

    with pytest.raises(SystemExit, match="requirements-tensorrt.txt"):
        compile_kernel("")


def test_a_kernel_that_does_not_compile_says_why() -> None:
    with pytest.raises(Exception, match="not_declared"):
        compile_kernel('extern "C" __global__ void broken() { not_declared(); }')
