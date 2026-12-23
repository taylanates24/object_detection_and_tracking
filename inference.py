"""Detect and track the objects of a video.

python inference.py --infer_cfg inference.yaml
"""

import argparse
import time
from typing import Protocol

import cv2
import numpy as np

from config import DetectorConfig, read_config
from tracking import Detections, Tracker, Tracks
from utils import draw_boxes


class Detector(Protocol):
    """Finds the objects in one image."""

    class_names: tuple[str, ...]  # the name of every label

    def detect(self, image: np.ndarray) -> Detections:
        """Return boxes as y1, x1, y2, x2 in pixels, with their scores and labels."""


def load_detector(config: DetectorConfig) -> Detector:
    """Load the model of the `detector` section; only this needs its packages."""
    from detector import MmdetDetector

    return MmdetDetector(
        checkpoint_path=config.checkpoint_path,
        model_config_path=config.config,
        score_thr=config.score_thr,
    )


def frame_time(cap: cv2.VideoCapture, path: str) -> float:
    """Return the seconds between two frames; stop if the video does not tell."""
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not 0 < fps < np.inf:
        raise SystemExit(
            f"{path}: the frame rate reads as {fps}, so the tracker cannot count "
            "time. Is the file there, and a video?"
        )
    return 1 / fps


def process_frame(
    image: np.ndarray, detector: Detector | None, tracker: Tracker, dt: float
) -> Tracks:
    """Detect the objects in a frame, unless it is skipped, and track them.

    Args:
        image: The frame.
        detector: The detection module, or None on a skipped frame.
        tracker: Keeps the tracks from frame to frame of one video.
        dt: Seconds since the frame before.

    Returns:
        All live tracks; `Tracks.visible` picks the ones to show.
    """
    detections = None if detector is None else detector.detect(image)
    return tracker.update(detections, dt)


def draw_tracks(
    image: np.ndarray,
    tracks: Tracks,
    class_names: tuple[str, ...],
    colors: list[tuple[int, ...]],
) -> None:
    """Draw the box, class and score of every track into the image."""
    for box, label, score in zip(
        tracks.boxes, tracks.labels, tracks.scores, strict=True
    ):
        draw_boxes(image, box, 2, class_names, label, score, colors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--infer_cfg", type=str, default="inference.yaml", help="inference config file"
    )

    args = parser.parse_args()

    config = read_config(args.infer_cfg)
    settings = config.tracking

    cap = cv2.VideoCapture(config.input_video)
    dt = frame_time(cap, config.input_video)

    colors = [
        (255, 255, 0),
        (0, 255, 255),
        (241, 101, 72),
        (128, 128, 0),
        (128, 0, 128),
        (0, 0, 255),
        (128, 0, 128),
        (128, 0, 0),
        (128, 0, 128),
        (255, 0, 255),
    ]

    detector = load_detector(config.detector)

    if config.output_video is not None:
        frame_width = int(cap.get(3))
        frame_height = int(cap.get(4))
        size = (frame_width, frame_height)
        result = cv2.VideoWriter(
            config.output_video, cv2.VideoWriter_fourcc(*"mp4v"), 30, size
        )

    tracker = Tracker(settings.tracker)
    frame_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        st = time.time()
        found_by = detector if settings.detects_on(frame_count) else None
        tracks = process_frame(frame, found_by, tracker, dt)
        shown = tracks.visible(settings.keep_lost)
        draw_tracks(frame, shown, detector.class_names, colors)
        end = time.time()
        print("process time: ", 1000 * (end - st))
        frame_count += 1

        if config.output_video is not None:
            result.write(frame)

    cap.release()

    if config.output_video is not None:
        result.release()
