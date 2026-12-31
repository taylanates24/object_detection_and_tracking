"""Read and write video files."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from itertools import count
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np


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

    def frames(self) -> Iterator[Frame]:
        """Yield every frame up to the end of the file."""
        for number in count():
            found, image = self.capture.read()
            if not found:
                return
            seconds = self.capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            yield Frame(number, seconds, image)


class Output:
    """Writes frames to a file, or nowhere if there is no writer."""

    def __init__(self, writer: cv2.VideoWriter | None) -> None:
        self._writer = writer

    def write(self, frame: Frame) -> None:
        """Take the next frame of the video.

        Its image is no longer the caller's: it may hold another frame at any time
        after the call.
        """
        if self._writer is not None:
            self._writer.write(frame.image)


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
        yield Video(capture, fps, (width, height), frame_count)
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
    try:
        if not writer.isOpened():
            raise SystemExit(
                f"{path}: cannot be written as a video at {video.fps:g} frames per "
                "second. Is it an .mp4?"
            )
        yield Output(writer)
    finally:
        writer.release()
