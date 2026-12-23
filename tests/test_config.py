"""`config.py`: the config file of the program."""

from pathlib import Path

import pytest
import yaml

from config import KEYS, Config, DetectorConfig, Settings, read_config, read_settings
from evaluation.runner import ROOT
from tracking import TrackerConfig

FILE = {
    "tracker": {"max_age": 2},
    "detector": {"checkpoint_path": "model.pth", "config": "m.py", "score_thr": 0.5},
    "input_video": "in.mp4",
    "save_video": True,
    "save_video_path": "out.mp4",
}


def _write(folder: Path, values: dict) -> str:
    path = folder / "config.yaml"
    path.write_text(yaml.safe_dump(values))
    return str(path)


def test_the_whole_file_becomes_one_value(tmp_path: Path) -> None:
    config = read_config(_write(tmp_path, FILE))

    assert config == Config(
        tracking=Settings(TrackerConfig(max_age=2), 0.1, 0),
        detector=DetectorConfig("model.pth", "m.py", 0.5),
        input_video="in.mp4",
        output_video="out.mp4",
    )


def test_no_video_is_written_without_save_video(tmp_path: Path) -> None:
    config = read_config(_write(tmp_path, {**FILE, "save_video": False}))

    assert config.output_video is None


def test_the_detector_runs_on_every_third_frame_after_two_skipped_ones() -> None:
    settings = read_settings({"skip_frame": 2}, "x.yaml")

    ran = [settings.detects_on(number) for number in range(7)]

    assert ran == [True, False, False, True, False, False, True]


def test_the_config_of_the_repository_states_the_defaults() -> None:
    section = yaml.safe_load((ROOT / "inference.yaml").read_text())["tracker"]

    settings = read_settings(section, "inference.yaml")

    assert settings == read_settings({}, "inference.yaml")
    assert settings == Settings(TrackerConfig(), 0.1, 0)
    assert sorted(section) == sorted(KEYS)


def test_every_setting_can_be_set() -> None:
    section = {
        "iou_threshold": 0.5,
        "min_hits": 4,
        "max_age": 2.5,
        "keep_lost": 0.3,
        "skip_frame": 1,
    }

    settings = read_settings(section, "x.yaml")

    config = TrackerConfig(iou_threshold=0.5, min_hits=4, max_age=2.5)
    assert settings == Settings(config, 0.3, 1)


def test_a_config_of_the_first_tracker_is_refused() -> None:
    section = {"max_age": 3, "min_hits": 1, "skip_frame": 0, "iou_thr": 0.3}

    with pytest.raises(SystemExit) as refused:
        read_settings(section, "old.yaml")

    message = str(refused.value)
    assert message.startswith("old.yaml:")
    assert "Rename iou_thr to iou_threshold" in message
    assert "max_age is now in seconds, not frames" in message
    assert "min_hits counts the first detection" in message


def test_a_key_that_is_not_known_is_refused() -> None:
    with pytest.raises(SystemExit, match=r"unknown tracker key max_gae\..*\(seconds\)"):
        read_settings({"max_gae": 1}, "x.yaml")


SECONDS = "a number of seconds, 0 or more"


@pytest.mark.parametrize(
    "key, value, expected",
    [
        ("iou_threshold", 2, "a number above 0, at most 1"),
        ("iou_threshold", 0, "a number above 0, at most 1"),
        ("min_hits", 0, "a whole number, 1 or more"),
        ("min_hits", 1.5, "a whole number, 1 or more"),
        ("max_age", -1, SECONDS),
        ("max_age", "1s", SECONDS),
        ("max_age", None, SECONDS),
        ("max_age", True, SECONDS),
        ("max_age", float("nan"), SECONDS),
        ("max_age", float("inf"), SECONDS),
        ("keep_lost", -1, SECONDS),
        ("skip_frame", -1, "a whole number of frames, 0 or more"),
        ("skip_frame", 0.5, "a whole number of frames, 0 or more"),
    ],
)
def test_a_value_that_makes_no_sense_is_refused(
    key: str, value: object, expected: str
) -> None:
    with pytest.raises(SystemExit) as refused:
        read_settings({key: value}, "x.yaml")

    message = f"x.yaml: tracker key {key} is {value!r}; it must be {expected}."
    assert str(refused.value) == message


@pytest.mark.parametrize(
    "key, value",
    [
        ("iou_threshold", 1),
        ("min_hits", 1),
        ("max_age", 0),
        ("max_age", 3),
        ("keep_lost", 0),
        ("skip_frame", 0),
    ],
)
def test_the_ends_of_the_ranges_are_accepted(key: str, value: int) -> None:
    read_settings({key: value}, "x.yaml")
