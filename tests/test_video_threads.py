"""The threads that decode and encode, and how the program gets along with them.

The videos are made here. No two of their frames look alike, so a frame that is lost
or written in the place of another shows in the output.
"""

import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from evaluation.runner import ROOT
from motkit.video import AHEAD, open_output, open_video
from motkit.video_threads import ReadAhead, WriteBehind
from tests.time_limit import limited_time  # noqa: F401 - a fixture

SIZE = (128, 64)  # width, height
FRAMES = 40  # many times what waits between the threads
FPS = 30
STILL = 0.3  # seconds in which a thread does all that it can


pytestmark = pytest.mark.usefixtures("limited_time")


def _write(path: Path, images: list[np.ndarray]) -> None:
    height, width = images[0].shape[:2]
    code = cv2.VideoWriter.fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), code, FPS, (width, height))
    for image in images:
        writer.write(image)
    writer.release()


def _read(path: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    images = []
    while (found := capture.read())[0]:
        images.append(found[1])
    capture.release()
    return images


@pytest.fixture
def source(tmp_path: Path) -> Path:
    """A video of coarse noise, another one in every frame."""
    noise = np.random.default_rng(0)
    path = tmp_path / "in.mp4"
    small = noise.integers(0, 256, (FRAMES, 4, 8, 3), np.uint8)
    _write(path, [cv2.resize(one, SIZE, interpolation=0) for one in small])
    return path


def _copy(source: Path, out: Path | None) -> Iterator[int]:
    """Copy a video as the program does; yield before every frame is handed over."""
    path = None if out is None else str(out)
    with open_video(str(source)) as video, open_output(path, video) as output:
        for frame in video.frames():
            yield frame.number
            output.write(frame)


def _wait_for(condition: Callable[[], bool]) -> None:
    while not condition():  # the fixture ends a wait that is in vain
        time.sleep(0.01)


@pytest.mark.parametrize("written", [True, False])
def test_every_frame_is_written_as_opencv_alone_writes_it(
    source: Path, tmp_path: Path, written: bool
) -> None:
    _write(tmp_path / "expected.mp4", _read(source))
    out = tmp_path / "out.mp4"

    numbers = list(_copy(source, out if written else None))

    assert numbers == list(range(FRAMES))
    assert out.exists() == written
    if written:
        expected = _read(tmp_path / "expected.mp4")
        assert len({image.tobytes() for image in expected}) == FRAMES
        np.testing.assert_array_equal(_read(out), expected)


@pytest.mark.parametrize("slow", ["read", "write"])
def test_no_frame_is_lost_while_a_thread_is_slow(
    source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, slow: str
) -> None:
    _write(tmp_path / "expected.mp4", _read(source))
    name = "VideoCapture" if slow == "read" else "VideoWriter"
    opened = getattr(cv2, name)

    class Slow:
        fourcc = staticmethod(cv2.VideoWriter.fourcc)

        def __init__(self, *arguments: Any) -> None:
            self._opened = opened(*arguments)

        def __getattr__(self, attribute: str) -> Any:
            value = getattr(self._opened, attribute)
            if attribute != slow:
                return value

            def later(*arguments: Any) -> Any:
                time.sleep(0.005)
                return value(*arguments)

            return later

    with monkeypatch.context() as patched:
        patched.setattr(cv2, name, Slow)
        list(_copy(source, tmp_path / "out.mp4"))

    expected = _read(tmp_path / "expected.mp4")
    np.testing.assert_array_equal(_read(tmp_path / "out.mp4"), expected)


def test_only_a_few_items_are_made_before_they_are_asked_for() -> None:
    made = []

    def items() -> Iterator[int]:
        for number in range(100):
            made.append(number)
            yield number

    ahead = ReadAhead("counting", 3)
    taken = ahead.run(items())

    assert next(taken) == 0
    _wait_for(lambda: len(made) == 5)  # the one taken, 3 that wait and 1 in hand
    time.sleep(STILL)
    assert len(made) == 5
    assert list(taken) == list(range(1, 100))
    ahead.close()


def test_closing_ends_a_thread_that_waits_for_room() -> None:
    before = threading.active_count()
    ahead = ReadAhead("counting", 2)
    assert next(ahead.run(iter(range(100)))) == 0

    ahead.close()

    assert threading.active_count() == before


def test_a_thread_that_was_never_started_can_be_closed() -> None:
    ahead = ReadAhead("counting", 2)

    ahead.close()


def test_an_error_of_reading_comes_after_the_items_before_it() -> None:
    def items() -> Iterator[int]:
        yield from range(5)
        raise ValueError("the file is torn")

    ahead = ReadAhead("reading", 2)
    taken = []

    with pytest.raises(RuntimeError, match="reading failed") as failed:
        taken.extend(ahead.run(items()))
    ahead.close()

    assert taken == list(range(5))
    assert str(failed.value.__cause__) == "the file is torn"


def test_items_are_written_in_their_order_before_the_end() -> None:
    done: list[object] = []
    behind = WriteBehind("writing", 2, done.append, lambda: done.append("finished"))

    for number in range(20):
        behind.put(number)
    behind.close()

    assert done == [*range(20), "finished"]


def test_only_a_few_items_wait_to_be_written() -> None:
    go, taken = threading.Event(), []

    def write(item: int) -> None:
        go.wait()

    behind = WriteBehind("writing", 3, write, lambda: None)

    def put_all() -> None:
        for number in range(20):
            behind.put(number)
            taken.append(number)

    putting = threading.Thread(target=put_all)
    putting.start()
    _wait_for(lambda: len(taken) == 4)  # 3 wait and 1 is in hand
    time.sleep(STILL)
    assert len(taken) == 4
    go.set()
    putting.join()
    behind.close()


def test_an_error_of_writing_is_told_every_time_and_nothing_more_is_written() -> None:
    queued = threading.Event()
    done: list[object] = []

    def write(item: int) -> None:
        if item == 3:
            queued.wait()
            raise OSError("the disk is full")
        done.append(item)

    behind = WriteBehind("writing", 5, write, lambda: done.append("finished"))
    for number in range(8):  # 4 of them wait behind the one that fails
        behind.put(number)
    queued.set()
    _wait_for(lambda: behind._error is not None)

    for again in (lambda: behind.put(8), lambda: behind.put(9), behind.close):
        with pytest.raises(RuntimeError, match="writing failed") as failed:
            again()

    assert done == [0, 1, 2, "finished"]
    assert str(failed.value.__cause__) == "the disk is full"


class _Writer:
    """A writer of OpenCV that fails at its third frame."""

    fourcc = staticmethod(cv2.VideoWriter.fourcc)

    def __init__(self, *target: Any) -> None:
        self.written = 0

    def isOpened(self) -> bool:  # noqa: N802 - the name of OpenCV
        return True

    def write(self, image: np.ndarray) -> None:
        if self.written == 2:
            raise OSError("the disk is full")
        self.written += 1

    def release(self) -> None:
        pass


@pytest.mark.parametrize("frames", [3, FRAMES])
def test_an_error_of_writing_stops_the_program(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, frames: int
) -> None:
    """Also one at the last frame, which only the end of the video tells."""
    path = tmp_path / "in.mp4"
    _write(path, [np.zeros((64, 128, 3), np.uint8)] * frames)
    monkeypatch.setattr(cv2, "VideoWriter", _Writer)

    with pytest.raises(RuntimeError, match="encoding the video failed"):
        list(_copy(path, tmp_path / "out.mp4"))


def test_the_error_of_the_program_is_not_hidden_by_one_of_writing(
    source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cv2, "VideoWriter", _Writer)

    with (
        pytest.raises(ValueError, match="no pen"),
        open_video(str(source)) as video,
        open_output(str(tmp_path / "out.mp4"), video) as output,
    ):
        for frame in video.frames():
            output.write(frame)
            if frame.number == 2:
                raise ValueError("no pen")


def test_the_frames_before_an_error_of_the_program_are_in_the_file(
    source: Path, tmp_path: Path
) -> None:
    _write(tmp_path / "expected.mp4", _read(source)[:10])

    with pytest.raises(ValueError, match="no pen"):
        for number in _copy(source, tmp_path / "out.mp4"):
            if number == 10:
                raise ValueError("no pen")

    expected = _read(tmp_path / "expected.mp4")
    np.testing.assert_array_equal(_read(tmp_path / "out.mp4"), expected)


def test_nothing_is_left_after_many_videos(source: Path, tmp_path: Path) -> None:
    def left() -> tuple[int, int]:
        return threading.active_count(), len(os.listdir("/proc/self/fd"))

    list(_copy(source, tmp_path / "out.mp4"))  # the first one may load what stays
    before = left()

    for _ in range(3):
        list(_copy(source, tmp_path / "out.mp4"))
    with pytest.raises(ValueError), open_video(str(source)) as video:
        next(video.frames())
        raise ValueError

    assert left() == before


def test_the_decoder_stops_when_the_video_is_left_early(source: Path) -> None:
    before = threading.active_count()

    with open_video(str(source)) as video:
        frames = video.frames()
        assert next(frames).number == 0
        time.sleep(STILL)
        assert threading.active_count() == before + 1
        assert video.decoder._items.qsize() == AHEAD

    assert threading.active_count() == before


# Copies a video slowly and says when some frames are written.
SLOW_COPY = """
    import sys, time
    from motkit.video import open_output, open_video

    with open_video(sys.argv[1]) as video, open_output(sys.argv[2], video) as out:
        for frame in video.frames():
            out.write(frame)
            if frame.number == 5:
                print("five", flush=True)
            time.sleep(0.05)
"""


def test_a_program_that_is_stopped_by_ctrl_c_ends_and_leaves_a_video(
    source: Path, tmp_path: Path
) -> None:
    script = tmp_path / "slow_copy.py"
    script.write_text(textwrap.dedent(SLOW_COPY))
    out = tmp_path / "out.mp4"
    program = subprocess.Popen(
        [sys.executable, str(script), str(source), str(out)],
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert program.stdout is not None
    assert program.stdout.readline() == "five\n"

    program.send_signal(signal.SIGINT)
    _, errors = program.communicate(timeout=10)

    assert 5 <= len(_read(out)) < FRAMES
    assert errors.count("Traceback") == 1
    assert errors.rstrip().endswith("KeyboardInterrupt")
