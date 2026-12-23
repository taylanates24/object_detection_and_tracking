"""`video.py`: what it takes from a video file."""

import types

import pytest

from video import frame_rate


@pytest.mark.parametrize("fps", [0.0, -1.0, float("nan"), float("inf")])
def test_a_video_without_a_frame_rate_is_refused(fps: float) -> None:
    capture = types.SimpleNamespace(get=lambda prop: fps)

    with pytest.raises(SystemExit, match="in.mp4: the frame rate reads as"):
        frame_rate(capture, "in.mp4")


def test_the_frame_rate_comes_from_the_video() -> None:
    capture = types.SimpleNamespace(get=lambda prop: 25.0)

    assert frame_rate(capture, "in.mp4") == 25.0
