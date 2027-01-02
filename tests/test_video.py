"""`motkit/video.py`: what it takes from a video file."""

import types
from pathlib import Path

import cv2
import numpy as np
import pytest

from motkit.video import frame_rate, open_video


@pytest.mark.parametrize("fps", [0.0, -1.0, float("nan"), float("inf")])
def test_a_video_without_a_frame_rate_is_refused(fps: float) -> None:
    capture = types.SimpleNamespace(get=lambda prop: fps)

    with pytest.raises(SystemExit, match="in.mp4: the frame rate reads as"):
        frame_rate(capture, "in.mp4")


def test_the_frame_rate_comes_from_the_video() -> None:
    capture = types.SimpleNamespace(get=lambda prop: 25.0)

    assert frame_rate(capture, "in.mp4") == 25.0


@pytest.mark.parametrize("fps", [25, 29.97])
def test_every_frame_has_its_number_and_its_time(tmp_path: Path, fps: float) -> None:
    path = str(tmp_path / "in.mp4")
    writer = cv2.VideoWriter(path, cv2.VideoWriter.fourcc(*"mp4v"), fps, (64, 32))
    for number in range(5):
        writer.write(np.full((32, 64, 3), 40 * number, np.uint8))
    writer.release()

    with open_video(path) as video:
        frames = list(video.frames())

    assert [frame.number for frame in frames] == [0, 1, 2, 3, 4]
    times = [frame.seconds for frame in frames]
    assert times == pytest.approx([number / fps for number in range(5)], abs=1e-3)
    shades = [round(float(frame.image.mean()) / 40) for frame in frames]
    assert shades == [0, 1, 2, 3, 4]
