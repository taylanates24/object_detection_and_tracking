"""Read and write video files, decoding and encoding in threads beside the program."""

import os
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from itertools import count
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from motkit.video_threads import ReadAhead, WriteBehind

# Frames that wait between a thread and the program, on the way in and on the way out;
# more add latency and no speed, as a video file always fills the queues
AHEAD = 1


def frame_rate(capture: cv2.VideoCapture, path: str) -> float:
    """Return the frames per second; stop if the video does not tell."""
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not 0 < fps < np.inf:
        raise SystemExit(
            f"{path}: the frame rate reads as {fps}, so the tracker cannot count time."
        )
    return fps


class Frame(NamedTuple):
    """A frame of a video."""

    number: int  # from 0, in the order of the video
    seconds: float  # when it is shown, as the file says
    image: np.ndarray  # height x width x 3, blue first


class Video(NamedTuple):
    """An open video file."""

    capture: cv2.VideoCapture
    fps: float
    size: tuple[int, int]  # width, height
    frame_count: int  # as the header of the file says, which may be wrong
    decoder: ReadAhead  # reads the capture in its thread

    def frames(self) -> Iterator[Frame]:
        """Yield every frame up to the end of the file, decoded ahead in a thread."""
        return self.decoder.run(self._decode())

    def _decode(self) -> Iterator[Frame]:
        for number in count():
            found, image = self.capture.read()
            if not found:
                return
            seconds = self.capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            yield Frame(number, seconds, image)


class Output:
    """Writes frames to a file in a thread, or nowhere if there is no encoder."""

    def __init__(self, encoder: WriteBehind[np.ndarray] | None) -> None:
        self._encoder = encoder

    def write(self, frame: Frame) -> None:
        """Take the next frame of the video.

        Its image is no longer the caller's: it may hold another frame at any time
        after the call. An error of the thread that writes is raised here or later.
        """
        if self._encoder is not None:
            self._encoder.put(frame.image)


@contextmanager
def open_video(path: str) -> Iterator[Video]:
    """Open a video for reading; it is closed on leaving the block."""
    capture = cv2.VideoCapture(path)
    try:
        if not capture.isOpened():
            raise SystemExit(
                f"{path}: cannot be opened. Is the file there, and a video?"
            )
        fps = frame_rate(capture, path)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        decoder = ReadAhead("decoding the video", AHEAD)
        try:
            yield Video(capture, fps, (width, height), frame_count, decoder)
        finally:
            decoder.close()
    finally:
        capture.release()


def check_output(path: str | None, source: str) -> None:
    """Stop if the output video could not be written; no file is touched.

    `source` is the input video, which must not be the output under any name.
    """
    if path is None:
        return
    output = Path(path)
    if not output.parent.is_dir():
        raise SystemExit(f"{path}: there is no folder {output.parent}.")
    if output.is_dir():
        raise SystemExit(f"{path}: this is a folder; name the output video.")
    exists = output.exists()
    if exists and os.path.exists(source) and os.path.samefile(path, source):
        raise SystemExit(f"{path}: this is the input video; it would be overwritten.")
    if not os.access(output if exists else output.parent, os.W_OK):
        raise SystemExit(f"{path}: no right to write here.")


def check_encoder(path: str | None, encoder: str) -> None:
    """Stop if the output is asked for from an encoder that this program lacks."""
    if path is not None and encoder != "mp4v":
        raise SystemExit(
            f"{path}: save_video_encoder: {encoder} is only in the C++ program; set "
            "it to mp4v to run this one."
        )


@contextmanager
def open_output(path: str | None, video: Video) -> Iterator[Output]:
    """Open an mp4 file with the frame rate and size of `video`.

    Without a path nothing is written. The file is complete once the block is left,
    also after an error.
    """
    if path is None:
        yield Output(None)
        return
    code = cv2.VideoWriter.fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, code, video.fps, video.size)
    if not writer.isOpened():
        writer.release()
        raise SystemExit(
            f"{path}: cannot be written as a video at {video.fps:g} frames per "
            "second. Is it an .mp4?"
        )
    # the thread releases the writer itself, after the last frame
    encoder = WriteBehind("encoding the video", AHEAD, writer.write, writer.release)
    try:
        yield Output(encoder)
    except BaseException:
        with suppress(Exception):  # the error of the block is the one to tell
            encoder.close()
        raise
    encoder.close()
