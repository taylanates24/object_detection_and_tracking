"""Detect and track the objects of a video: what `inference.py` runs."""

import argparse
import logging
import time
from collections.abc import Callable, Generator, Iterable, Iterator, Sequence
from contextlib import closing, suppress
from typing import Protocol, runtime_checkable

import numpy as np

from motkit.config import Config, DetectorConfig, read_config
from motkit.drawing import draw_tracks
from motkit.tracking import Detections, Tracker, Tracks
from motkit.video import Frame, check_encoder, check_output, open_output, open_video

log = logging.getLogger(__name__)


class Finder(Protocol):
    """Finds the objects in an image."""

    def detect(self, image: np.ndarray) -> Detections:
        """Return boxes as y1, x1, y2, x2 in pixels, with their scores and labels."""


class Detector(Finder, Protocol):
    """Finds the objects in one image after the other."""

    class_names: tuple[str, ...]  # the name of every label


@runtime_checkable
class EarlyDetector(Detector, Protocol):
    """A detector that works on an image while the program does something else."""

    def start(self, image: np.ndarray) -> Finder:
        """Begin the work on `image`; what is returned finds the objects in it.

        `image` may be changed after the call, and the next one may be started before
        the detections of this one are asked for.
        """

    def wait(self) -> None:
        """Wait until nothing that was started is still running."""


# a frame, and what finds the objects in it, or None if it is skipped
Work = tuple[Frame, Finder | None]


def load_detector(config: DetectorConfig) -> Detector:
    """Load the model of the `detector` section; only this needs its packages."""
    from motkit.detection.detector import ModelDetector, batch_hint
    from motkit.detection.model import read_model

    model = read_model(config.model)
    from motkit.detection.trt_engine import TrtEngine  # needs TensorRT and a GPU

    engine = TrtEngine(config.engine)
    expected = (1, 3, model.height, model.width)
    if engine.input_shape != expected or engine.classes != len(model.classes):
        raise SystemExit(
            f"{config.engine} takes images of shape {engine.input_shape} and gives "
            f"{engine.classes} scores for a box; {config.model} says {expected} and "
            f"{len(model.classes)} classes." + batch_hint(engine.input_shape)
        )
    from motkit.detection.resample import runs_on_gpu

    if not runs_on_gpu(model):
        return ModelDetector(model, engine, config.score_thr)
    from motkit.detection.cuda_detector import CudaDetector

    return CudaDetector(model, engine, config.score_thr)


def start_on_each(
    frames: Iterable[Frame],
    detector: Detector,
    detects_on: Callable[[int], bool],
) -> Generator[Work, None, None]:
    """Yield every frame with what finds its objects.

    An `EarlyDetector` has started on the frame by then, and nothing of it is still
    running once this is closed.

    Args:
        frames: In the order of the video, each in memory of its own.
        detector: The detection module.
        detects_on: Whether the detector runs on the frame of a number; the others
            are skipped.
    """
    early = detector if isinstance(detector, EarlyDetector) else None
    try:
        for frame in frames:
            if not detects_on(frame.number):
                yield frame, None
            else:
                yield frame, early.start(frame.image) if early else detector
    finally:
        if early:
            with suppress(Exception):  # it belongs to a frame that nobody asks for
                early.wait()


def look_ahead[Item](items: Iterator[Item]) -> Iterator[Item]:
    """Yield the items in their order, each once the next one has been made.

    An error in making an item is raised after the items before it were yielded.
    """
    try:
        item = next(items)
    except StopIteration:
        return
    while True:
        try:
            following = next(items)
        except StopIteration:
            yield item
            return
        except Exception:
            yield item
            raise
        yield item
        item = following


def process_frame(
    image: np.ndarray, detector: Finder | None, tracker: Tracker, dt: float
) -> Tracks:
    """Detect the objects in a frame, unless it is skipped, and track them.

    Args:
        image: The frame.
        detector: The detection module, or what it returned when it was started on
            this frame. None on a skipped frame.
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
        seconds: Spent on the frames, from reading the first to the complete file.
        dropped: Detections that the tracker could not use.
    """
    if frames:
        log.info("frames: %d; %.1f frames a second", frames, frames / seconds)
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

    An `EarlyDetector` works on a frame while the one before it is tracked, drawn and
    written and the one after it is read. The frames are tracked and written in their
    order, and up to an error all frames before it.

    Args:
        config: What the config file says.
        load: Returns the detector. A model takes long to load, so it is called after
            the files are checked. The output file is opened only after it, so a
            model that does not load leaves an older output as it is.
    """
    settings = config.tracking
    tracker = Tracker(settings.tracker)
    frames = 0
    with open_video(config.input_video) as video:
        check_output(config.output_video, config.input_video)
        check_encoder(config.output_video, config.encoder)
        detector = load(config.detector)
        with open_output(config.output_video, video) as output:
            start = time.perf_counter()
            work = start_on_each(video.frames(), detector, settings.detects_on)
            with closing(work):
                early = isinstance(detector, EarlyDetector)
                ahead = look_ahead(work) if early else work
                for frame, found_by in ahead:
                    image = frame.image
                    tracks = process_frame(image, found_by, tracker, 1 / video.fps)
                    shown = tracks.visible(settings.keep_lost)
                    draw_tracks(image, shown, detector.class_names)
                    output.write(frame)  # and the image is not touched any more
                    frames += 1
        seconds = time.perf_counter() - start
    report(frames, video.frame_count, seconds, tracker.dropped_detections)


def start(config: str) -> None:
    """Run the program on a config file, with its messages on the terminal."""
    logging.basicConfig(format="%(levelname)s: %(message)s")
    log.setLevel(logging.INFO)  # not the root: the packages of a model log there
    run(read_config(config), load_detector)


def main(arguments: Sequence[str] | None = None) -> None:
    """Run the program with the arguments of the command line."""
    parser = argparse.ArgumentParser(
        description="Detect and track the objects of a video."
    )
    parser.add_argument(
        "--infer_cfg", default="inference.yaml", help="inference config file"
    )
    start(parser.parse_args(arguments).infer_cfg)
