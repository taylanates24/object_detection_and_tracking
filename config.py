"""Read and check the config file of the program."""

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import yaml

from tracking import TrackerConfig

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


class Settings(NamedTuple):
    """The `tracker` section of the config file."""

    tracker: TrackerConfig
    keep_lost: float  # seconds
    skip_frame: int  # frames without detection after each one with it

    def detects_on(self, number: int) -> bool:
        """Whether the detector runs on the frame with this number."""
        return number % (self.skip_frame + 1) == 0


def _check_values(section: dict[str, Any], path: str) -> None:
    """Stop at a value of the wrong type or outside its range."""
    for key, value in section.items():
        kinds, allows, expected = RULES[key]
        # True is an int to Python, but `max_age: yes` is a mistake
        if isinstance(value, bool) or not isinstance(value, kinds) or not allows(value):
            raise SystemExit(
                f"{path}: tracker key {key} is {value!r}; it must be {expected}."
            )


def read_settings(section: dict[str, Any], path: str) -> Settings:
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


class DetectorConfig(NamedTuple):
    """The `detector` section of the config file."""

    checkpoint_path: str
    config: str  # of the model
    score_thr: float


class Config(NamedTuple):
    """The whole config file."""

    tracking: Settings
    detector: DetectorConfig
    input_video: str
    output_video: str | None  # None: no video is written


def read_config(path: str) -> Config:
    """Read a config file."""
    with open(path) as file:
        values = yaml.safe_load(file)
    detector, output = values["detector"], values["save_video_path"]
    return Config(
        tracking=read_settings(values["tracker"], path),
        detector=DetectorConfig(
            detector["checkpoint_path"], detector["config"], detector["score_thr"]
        ),
        input_video=values["input_video"],
        output_video=output if values["save_video"] else None,
    )
