"""Read and check the config file of the program."""

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import yaml

from tracking import TrackerConfig

KEEP_LOST = 0.1  # seconds for which a lost box is drawn, if the config does not say
SECONDS = "a number of seconds, 0 or more"
# for every key of a section: its types, its range and the range in words
Rule = tuple[tuple[type, ...], Callable[[Any], bool], str]
Rules = dict[str, Rule]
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
DETECTOR_RULES: Rules = {
    "checkpoint_path": A_PATH,
    "config": A_PATH,
    "score_thr": ((int, float), lambda x: 0 <= x <= 1, "a number from 0 to 1"),
}
SECTIONS = ("tracker", "detector")
FILE_RULES: Rules = {  # of the file itself, apart from its sections
    "input_video": A_PATH,
    "save_video": ((bool,), lambda x: True, "true or false"),
    "save_video_path": A_PATH,
}


class Settings(NamedTuple):
    """The `tracker` section of the config file."""

    tracker: TrackerConfig
    keep_lost: float  # seconds
    skip_frame: int  # frames without detection after each one with it

    def detects_on(self, number: int) -> bool:
        """Whether the detector runs on the frame with this number."""
        return number % (self.skip_frame + 1) == 0


def _check_mapping(section: object, name: str, path: str) -> dict[str, Any]:
    """Stop unless the section holds keys and values."""
    if not isinstance(section, dict):
        raise SystemExit(f"{path}: {name} must be a list of keys and values.")
    return section


def _check_values(values: dict[str, Any], rules: Rules, where: str, path: str) -> None:
    """Stop at a value of the wrong type or outside its range."""
    for key, value in values.items():
        kinds, allows, expected = rules[key]
        # True is an int to Python, but `max_age: yes` is a mistake
        wrong_bool = isinstance(value, bool) and bool not in kinds
        if wrong_bool or not isinstance(value, kinds) or not allows(value):
            raise SystemExit(
                f"{path}: {where}key {key} is {value!r}; it must be {expected}."
            )


def _check_keys(
    values: dict[str, Any], needed: tuple[str, ...], where: str, path: str
) -> None:
    """Stop unless the keys are exactly the needed ones."""
    unknown = [str(key) for key in values if key not in needed]
    if unknown:
        raise SystemExit(
            f"{path}: unknown {where}key {', '.join(unknown)}. The keys are "
            f"{', '.join(needed)}."
        )
    for key in needed:
        if key not in values:
            raise SystemExit(f"{path}: {where}key {key} is missing.")


def read_settings(section: dict[str, Any], path: str) -> Settings:
    """Check the `tracker` section; a key that is not given keeps its default.

    A key that is not known stops the program, and so does a value that makes no
    sense. So does a config of the first tracker, because the same names now count in
    other units.
    """
    section = _check_mapping(section, "tracker", path)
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
    _check_values(section, RULES, "tracker ", path)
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


def _read_detector(section: object, path: str) -> DetectorConfig:
    """Check the `detector` section."""
    values = _check_mapping(section, "detector", path)
    _check_keys(values, tuple(DETECTOR_RULES), "detector ", path)
    _check_values(values, DETECTOR_RULES, "detector ", path)
    return DetectorConfig(**values)


def read_config(path: str) -> Config:
    """Read and check a config file.

    Every key but those of `tracker` must be there, and no other one.
    """
    with open(path) as file:
        values = _check_mapping(yaml.safe_load(file), "the file", path)
    _check_keys(values, SECTIONS + tuple(FILE_RULES), "", path)
    _check_values({key: values[key] for key in FILE_RULES}, FILE_RULES, "", path)
    return Config(
        tracking=read_settings(values["tracker"], path),
        detector=_read_detector(values["detector"], path),
        input_video=values["input_video"],
        output_video=values["save_video_path"] if values["save_video"] else None,
    )
