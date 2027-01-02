"""Read and check the config file of the program."""

from typing import Any, NamedTuple

import numpy as np
import yaml

from motkit.config_checks import Rule, Rules, check_keys, check_mapping, check_values
from motkit.tracking import TrackerConfig

KEEP_LOST = 0.1  # seconds for which a lost box is drawn, if the config does not say
SECONDS = "a number of seconds, 0 or more"
RULES: Rules = {  # of `tracker`; every key may be left out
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
A_PATH: Rule = ((str,), lambda x: x != "", "a path")
OLD_DETECTOR_KEYS = ("checkpoint_path", "config")  # of the mmdetection detector
DETECTOR_RULES: Rules = {
    "model": A_PATH,
    "engine": A_PATH,
    "score_thr": ((int, float), lambda x: 0 <= x <= 1, "a number from 0 to 1"),
}
SECTIONS = ("tracker", "detector")
ENCODERS = ("mp4v", "nvenc")  # of the output video; nvenc is in the C++ program only
FILE_DEFAULTS: dict[str, Any] = {"save_video_encoder": ENCODERS[0]}  # may be left out
FILE_RULES: Rules = {  # of the file itself, apart from its sections
    "input_video": A_PATH,
    "save_video": ((bool,), lambda x: True, "true or false"),
    "save_video_path": A_PATH,
    "save_video_encoder": ((str,), lambda x: x in ENCODERS, "mp4v or nvenc"),
}


class Settings(NamedTuple):
    """The `tracker` section of the config file."""

    tracker: TrackerConfig
    keep_lost: float  # seconds
    skip_frame: int  # frames without detection after each one with it

    def detects_on(self, number: int) -> bool:
        """Whether the detector runs on the frame with this number."""
        return number % (self.skip_frame + 1) == 0


def read_settings(section: dict[str, Any], path: str) -> Settings:
    """Check the `tracker` section; a key that is not given keeps its default.

    A key that is not known stops the program, and so does a value that makes no
    sense. So does a config of the first tracker, because the same names now count in
    other units.
    """
    section = check_mapping(section, "tracker", path)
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
    check_values(section, RULES, "tracker ", path)
    values = dict(section)
    keep_lost = values.pop("keep_lost", KEEP_LOST)
    skip_frame = values.pop("skip_frame", 0)
    return Settings(TrackerConfig(**values), keep_lost, skip_frame)


class DetectorConfig(NamedTuple):
    """The `detector` section of the config file."""

    model: str  # the definition file of the model
    engine: str  # built from the exported model with export.build_engine
    score_thr: float


class Config(NamedTuple):
    """The whole config file."""

    tracking: Settings
    detector: DetectorConfig
    input_video: str
    output_video: str | None  # None: no video is written
    encoder: str  # one of ENCODERS


def _read_detector(section: object, path: str) -> DetectorConfig:
    """Check the `detector` section."""
    values = check_mapping(section, "detector", path)
    if any(key in values for key in OLD_DETECTOR_KEYS):
        raise SystemExit(
            f"{path}: this is a config of the mmdetection detector. checkpoint_path "
            "and config are gone: model names the definition file of the model, such "
            "as models/yolox_x.yaml, and engine the file that export.build_engine "
            "builds from its export. score_thr stays."
        )
    check_keys(values, tuple(DETECTOR_RULES), "detector ", path)
    check_values(values, DETECTOR_RULES, "detector ", path)
    return DetectorConfig(**values)


def read_config(path: str) -> Config:
    """Read and check a config file.

    Every key but `save_video_encoder` and those of `tracker` must be there, and no
    other one.
    """
    with open(path) as file:
        values = FILE_DEFAULTS | check_mapping(yaml.safe_load(file), "the file", path)
    check_keys(values, SECTIONS + tuple(FILE_RULES), "", path)
    check_values({key: values[key] for key in FILE_RULES}, FILE_RULES, "", path)
    return Config(
        tracking=read_settings(values["tracker"], path),
        detector=_read_detector(values["detector"], path),
        input_video=values["input_video"],
        output_video=values["save_video_path"] if values["save_video"] else None,
        encoder=values["save_video_encoder"],
    )
