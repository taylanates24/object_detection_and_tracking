"""Detect and track the objects of a video.

python inference.py --infer_cfg inference.yaml
"""

import argparse
import time
from collections.abc import Callable, Sequence
from typing import Protocol

import numpy as np

from config import Config, DetectorConfig, read_config
from drawing import draw_tracks
from tracking import Detections, Tracker, Tracks
from video import check_output, open_output, open_video


class Detector(Protocol):
    """Finds the objects in one image."""

    class_names: tuple[str, ...]  # the name of every label

    def detect(self, image: np.ndarray) -> Detections:
        """Return boxes as y1, x1, y2, x2 in pixels, with their scores and labels."""


def load_detector(config: DetectorConfig) -> Detector:
    """Load the model of the `detector` section; only this needs its packages."""
    from detector import MmdetDetector

    detector: Detector = MmdetDetector(
        checkpoint_path=config.checkpoint_path,
        model_config_path=config.config,
        score_thr=config.score_thr,
    )
    return detector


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


def run(config: Config, load: Callable[[DetectorConfig], Detector]) -> None:
    """Track the objects of the input video and write the output video.

    Args:
        config: What the config file says.
        load: Returns the detector. A model takes long to load, so it is called after
            the files are checked. The output file is opened only after it, so a
            model that does not load leaves an older output as it is.
    """
    settings = config.tracking
    tracker = Tracker(settings.tracker)
    with open_video(config.input_video) as video:
        check_output(config.output_video, config.input_video)
        detector = load(config.detector)
        with open_output(config.output_video, video) as output:
            for number, frame in enumerate(video.frames()):
                start = time.time()
                found_by = detector if settings.detects_on(number) else None
                tracks = process_frame(frame, found_by, tracker, 1 / video.fps)
                shown = tracks.visible(settings.keep_lost)
                draw_tracks(frame, shown, detector.class_names)
                print("process time: ", 1000 * (time.time() - start))
                output.write(frame)


def main(arguments: Sequence[str] | None = None) -> None:
    """Run the program with the arguments of the command line."""
    parser = argparse.ArgumentParser(
        description="Detect and track the objects of a video."
    )
    parser.add_argument(
        "--infer_cfg", default="inference.yaml", help="inference config file"
    )
    options = parser.parse_args(arguments)
    run(read_config(options.infer_cfg), load_detector)


if __name__ == "__main__":
    main()
