"""Detect and track the objects of a video.

python inference.py --infer_cfg inference.yaml
"""

import argparse
import time
from collections.abc import Callable
from typing import Any, NamedTuple, Protocol

import cv2
import numpy as np
import yaml

from tracking import Detections, Tracker, TrackerConfig, Tracks
from utils import draw_boxes

KEEP_LOST = 0.1  # seconds for which a lost box is drawn, if the config does not say
SECONDS = "a number of seconds, 0 or more"
# for every key of the `tracker` section: its types, its range and the range in words
RULES: dict[str, tuple[tuple[type, ...], Callable[[Any], bool], str]] = {
    "iou_threshold": (
        (int, float),
        lambda x: 0 < x <= 1,
        "a number above 0, at most 1",
    ),
    "min_hits": ((int,), lambda x: x >= 1, "a whole number, 1 or more"),
    "max_age": ((int, float), lambda x: 0 <= x < np.inf, SECONDS),
    "keep_lost": ((int, float), lambda x: 0 <= x < np.inf, SECONDS),
    "skip_frame": ((int,), lambda x: x >= 0, "a whole number of frames, 0 or more"),
}
KEYS = tuple(RULES)


class Detector(Protocol):
    """Finds the objects in one image."""

    class_names: tuple[str, ...]  # the name of every label

    def detect(self, image: np.ndarray) -> Detections:
        """Return boxes as y1, x1, y2, x2 in pixels, with their scores and labels."""


def load_detector(section: dict) -> Detector:
    """Load the model of the `detector` section; only this needs its packages."""
    from detector import MmdetDetector

    return MmdetDetector(
        checkpoint_path=section["checkpoint_path"],
        model_config_path=section["config"],
        score_thr=section["score_thr"],
    )


class Settings(NamedTuple):
    """The `tracker` section of the config file."""

    tracker: TrackerConfig
    keep_lost: float  # seconds
    skip_frame: int  # frames without detection after each one with it

    def detects_on(self, number: int) -> bool:
        """Whether the detector runs on the frame with this number."""
        return number % (self.skip_frame + 1) == 0


def _check_values(section: dict, path: str) -> None:
    """Stop at a value of the wrong type or outside its range."""
    for key, value in section.items():
        kinds, allows, expected = RULES[key]
        # True is an int to Python, but `max_age: yes` is a mistake
        if isinstance(value, bool) or not isinstance(value, kinds) or not allows(value):
            raise SystemExit(
                f"{path}: tracker key {key} is {value!r}; it must be {expected}."
            )


def read_settings(section: dict, path: str) -> Settings:
    """Check the `tracker` section; a key that is not given keeps its default.

    A key that is not known stops the program, and so does a value that makes no
    sense. So does a config of the first tracker, because the same names now count in
    other units.
    """
    if "iou_thr" in section:
        raise SystemExit(
            f"{path}: this is a config of the first tracker. Rename iou_thr to "
            "iou_threshold (overlap, default 0.2). The units changed too: max_age is "
            "now in seconds, not frames (default 1.0), and min_hits counts the first "
            "detection (default 2). keep_lost (seconds, default 0.1) is new; "
            "skip_frame is still in frames."
        )
    unknown = [str(key) for key in section if key not in KEYS]
    if unknown:
        raise SystemExit(
            f"{path}: unknown tracker key {', '.join(unknown)}. The keys are "
            "iou_threshold (overlap), min_hits (detections), max_age (seconds), "
            "keep_lost (seconds) and skip_frame (frames)."
        )
    _check_values(section, path)
    values = dict(section)
    keep_lost = values.pop("keep_lost", KEEP_LOST)
    skip_frame = values.pop("skip_frame", 0)
    return Settings(TrackerConfig(**values), keep_lost, skip_frame)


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

    opt = args.infer_cfg
    with open(opt) as config:
        opt = yaml.safe_load(config)

    settings = read_settings(opt["tracker"], args.infer_cfg)

    cap = cv2.VideoCapture(opt["input_video"])
    dt = frame_time(cap, opt["input_video"])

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

    detector = load_detector(opt["detector"])

    save_video = opt["save_video"]
    save_video_path = opt["save_video_path"]

    if save_video:
        frame_width = int(cap.get(3))
        frame_height = int(cap.get(4))
        size = (frame_width, frame_height)
        result = cv2.VideoWriter(
            save_video_path, cv2.VideoWriter_fourcc(*"mp4v"), 30, size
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

        if save_video:
            result.write(frame)

    cap.release()

    if save_video:
        result.release()
