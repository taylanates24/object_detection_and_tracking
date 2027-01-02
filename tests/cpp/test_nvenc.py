"""The output video of the C++ program written by NVENC, on an NVIDIA GPU.

    python -m pytest -m gpu -rs tests/cpp/test_nvenc.py

The program gets the scripted outputs of `test_program.py` through `fake_program`, so
it needs no model. What it writes is compared with the video of the Python program,
which has the same tracks drawn into it. `SORT_CPP_GPU_TOOLS` names the directory of
the built programs.
"""

import subprocess
from pathlib import Path

import numpy as np
import pytest

from tests.cpp.test_program import (
    Source,
    _cpp,
    _frames,
    _make_video,
    _python,
    _write_config,
)
from tests.cpp.tools import gpu_tool, run_tool

pytestmark = pytest.mark.gpu

OLDER = b"an older video"


@pytest.fixture(autouse=True)
def _gpu_build(monkeypatch: pytest.MonkeyPatch) -> None:
    """Take the programs from the build for the GPU; skip if there is none."""
    programs = Path(gpu_tool("fake_program")).parent
    monkeypatch.setenv("SORT_CPP_TOOLS", str(programs))


def _nvenc(
    folder: Path, fails: str = "nothing", at: int = 0
) -> subprocess.CompletedProcess:
    """Run the C++ program on `in.mp4` of the folder, writing `nvenc.mp4`."""
    output = str(folder / "nvenc.mp4")
    config = _write_config(folder, output, save_video_encoder="nvenc")
    return _cpp(folder, config, (fails, at))


def _info(path: Path) -> str:
    return run_tool("video_info", path).decode().strip()


def _difference(one: np.ndarray, other: np.ndarray) -> float:
    return float(np.abs(one.astype(int) - other.astype(int)).mean())


@pytest.mark.parametrize(
    "source, rate",
    [
        (Source(), "30/1"),
        (Source(size=(1280, 720), fps=29.97), "2997/100"),
        (Source(size=(322, 182), fps=60), "60/1"),
    ],
)
def test_the_video_is_h264_with_every_frame_of_the_input(
    tmp_path: Path, source: Source, rate: str
) -> None:
    _make_video(tmp_path / "in.mp4", source)

    done = _nvenc(tmp_path)

    assert done.returncode == 0, done.stderr.decode()
    width, height = source.size
    # the colours are those of BT.601, and the file says so
    said = f"h264 {width} {height} {source.frames} {rate} smpte170m tv"
    assert _info(tmp_path / "nvenc.mp4") == said


def test_the_pictures_are_those_of_the_mp4v_video(tmp_path: Path) -> None:
    _make_video(tmp_path / "in.mp4", Source(size=(640, 360)))
    _python(_write_config(tmp_path, str(tmp_path / "python.mp4")))

    done = _nvenc(tmp_path)

    assert done.returncode == 0, done.stderr.decode()
    expected = _frames(tmp_path / "python.mp4")
    written = _frames(tmp_path / "nvenc.mp4")
    assert len(written) == len(expected) > 0
    for number, picture in enumerate(written):
        difference = _difference(picture, expected[number])
        assert difference < 3, f"frame {number}"  # both lose something in coding
        if number:  # and it is this frame, not the one before it
            assert difference < _difference(picture, expected[number - 1])


def test_a_video_written_up_to_an_error_has_every_frame_before_it(
    tmp_path: Path,
) -> None:
    _make_video(tmp_path / "in.mp4", Source())
    with pytest.raises(RuntimeError, match="the model failed"):
        _python(_write_config(tmp_path, str(tmp_path / "python.mp4")), fails_at=17)

    done = _nvenc(tmp_path, "queue", 17)

    assert done.returncode == 1, done.stderr.decode()
    written = _frames(tmp_path / "nvenc.mp4")
    assert len(written) == len(_frames(tmp_path / "python.mp4")) > 0


def test_frames_that_nvenc_does_not_take_stop_the_program(tmp_path: Path) -> None:
    _make_video(tmp_path / "in.mp4", Source(size=(64, 32)))
    (tmp_path / "nvenc.mp4").write_bytes(OLDER)

    done = _nvenc(tmp_path)

    assert done.returncode == 1
    assert "nvenc.mp4: NVENC cannot be opened: " in done.stderr.decode()
    assert (tmp_path / "nvenc.mp4").read_bytes() == OLDER


def test_a_name_without_a_video_format_stops_the_program(tmp_path: Path) -> None:
    _make_video(tmp_path / "in.mp4", Source())
    (tmp_path / "notes.txt").write_bytes(b"notes")
    output = str(tmp_path / "notes.txt")

    done = _cpp(tmp_path, _write_config(tmp_path, output, save_video_encoder="nvenc"))

    assert done.returncode == 1
    assert "notes.txt: cannot be written as a video" in done.stderr.decode()
    assert (tmp_path / "notes.txt").read_bytes() == b"notes"
