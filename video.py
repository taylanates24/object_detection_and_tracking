"""Read and write video files."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import NamedTuple

import cv2
import numpy as np

OUTPUT_FPS = 30  # of every video that is written


def frame_rate(capture: cv2.VideoCapture, path: str) -> float:
    """Return the frames per second; stop if the video does not tell."""
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not 0 < fps < np.inf:
        raise SystemExit(
            f"{path}: the frame rate reads as {fps}, so the tracker cannot count "
            "time. Is the file there, and a video?"
        )
    return fps


class Video(NamedTuple):
    """An open video file."""

    capture: cv2.VideoCapture
    fps: float
    size: tuple[int, int]  # width, height

    def frames(self) -> Iterator[np.ndarray]:
        """Yield every frame up to the end of the file."""
        while True:
            found, frame = self.capture.read()
            if not found:
                return
            yield frame


class Output:
    """Writes frames to a file, or nowhere if there is no writer."""

    def __init__(self, writer: cv2.VideoWriter | None) -> None:
        self._writer = writer

    def write(self, frame: np.ndarray) -> None:
        if self._writer is not None:
            self._writer.write(frame)


@contextmanager
def open_video(path: str) -> Iterator[Video]:
    """Open a video for reading; it is closed on leaving the block."""
    capture = cv2.VideoCapture(path)
    try:
        fps = frame_rate(capture, path)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        yield Video(capture, fps, (width, height))
    finally:
        capture.release()


@contextmanager
def open_output(path: str | None, video: Video) -> Iterator[Output]:
    """Open an mp4 file of the size of `video`; without a path nothing is written.

    The file is complete once the block is left, also after an error.
    """
    if path is None:
        yield Output(None)
        return
    code = cv2.VideoWriter.fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, code, OUTPUT_FPS, video.size)
    try:
        yield Output(writer)
    finally:
        writer.release()
