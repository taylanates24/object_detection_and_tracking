"""Detect and track the objects of a video.

python inference.py --infer_cfg inference.yaml
"""

import argparse
import logging
import time
from collections.abc import Callable, Sequence
from typing import Protocol

import numpy as np

from config import Config, DetectorConfig, read_config
from drawing import draw_tracks
from tracking import Detections, Tracker, Tracks
from video import check_output, open_output, open_video

log = logging.getLogger(__name__)


class Detector(Protocol):
    """Finds the objects in one image."""

    class_names: tuple[str, ...]  # the name of every label

    def detect(self, image: np.ndarray) -> Detections:
        """Return boxes as y1, x1, y2, x2 in pixels, with their scores and labels."""


def load_detector(config: DetectorConfig) -> Detector:
    """Load the model of the `detector` section; only this needs its packages."""
    from detection.detector import ModelDetector
    from detection.model import read_model

    model = read_model(config.model)
    from detection.trt_engine import TrtEngine  # needs TensorRT and a GPU

    engine = TrtEngine(config.engine)
    expected = (1, 3, model.height, model.width)
    if engine.input_shape != expected or engine.classes != len(model.classes):
        raise SystemExit(
            f"{config.engine} takes images of shape {engine.input_shape} and gives "
            f"{engine.classes} scores for a box; {config.model} says {expected} and "
            f"{len(model.classes)} classes."
        )
    from detection.resample import runs_on_gpu

    if not runs_on_gpu(model):
        return ModelDetector(model, engine, config.score_thr)
    from detection.cuda_detector import CudaDetector

    return CudaDetector(model, engine, config.score_thr)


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


def report(frames: int, expected: int, seconds: float, dropped: int) -> None:
    """Log what a run did, and warn about what was lost.

    Args:
        frames: The number of frames that were read.
        expected: The number of frames that the header of the video states.
        seconds: Spent to detect, track and draw, without reading and writing.
        dropped: Detections that the tracker could not use.
    """
    if frames:
        each = 1000 * seconds / frames
        log.info("frames: %d; %.1f ms a frame to detect, track and draw", frames, each)
    else:
        log.warning("no frame could be read")
    if frames < expected:
        log.warning(
            "only %d of the %d frames of the video were read; it may be damaged",
            frames,
            expected,
        )
    if dropped:
        log.warning(
            "dropped detections: %d (no finite score, or no box with an area)",
            dropped,
        )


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
    frames, seconds = 0, 0.0
    with open_video(config.input_video) as video:
        check_output(config.output_video, config.input_video)
        detector = load(config.detector)
        with open_output(config.output_video, video) as output:
            for number, frame in enumerate(video.frames()):
                start = time.perf_counter()
                found_by = detector if settings.detects_on(number) else None
                tracks = process_frame(frame, found_by, tracker, 1 / video.fps)
                shown = tracks.visible(settings.keep_lost)
                draw_tracks(frame, shown, detector.class_names)
                seconds += time.perf_counter() - start
                output.write(frame)
                frames = number + 1
    report(frames, video.frame_count, seconds, tracker.dropped_detections)


def main(arguments: Sequence[str] | None = None) -> None:
    """Run the program with the arguments of the command line."""
    parser = argparse.ArgumentParser(
        description="Detect and track the objects of a video."
    )
    parser.add_argument(
        "--infer_cfg", default="inference.yaml", help="inference config file"
    )
    options = parser.parse_args(arguments)
    logging.basicConfig(format="%(levelname)s: %(message)s")
    log.setLevel(logging.INFO)  # not the root: the packages of a model log there
    run(read_config(options.infer_cfg), load_detector)


if __name__ == "__main__":
    main()
