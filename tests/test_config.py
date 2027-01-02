"""`motkit/config.py`: the config file of the program."""

from pathlib import Path

import pytest
import yaml

from evaluation.runner import ROOT
from motkit.config import (
    KEYS,
    Config,
    DetectorConfig,
    Settings,
    read_config,
    read_settings,
)
from motkit.detection.model import read_model
from motkit.detection.resample import runs_on_gpu
from motkit.tracking import TrackerConfig

FILE = {
    "tracker": {"max_age": 2},
    "detector": {"model": "m.yaml", "engine": "m.engine", "score_thr": 0.5},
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
        detector=DetectorConfig("m.yaml", "m.engine", 0.5),
        input_video="in.mp4",
        output_video="out.mp4",
        encoder="mp4v",  # the file does not name one
    )


@pytest.mark.parametrize("encoder", ["mp4v", "nvenc"])
def test_the_encoder_of_the_output_may_be_named(tmp_path: Path, encoder: str) -> None:
    values = {**FILE, "save_video_encoder": encoder}

    assert read_config(_write(tmp_path, values)).encoder == encoder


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


def _refused(folder: Path, values: object) -> str:
    """Return the message with which this config file is refused."""
    path = _write(folder, values)
    with pytest.raises(SystemExit) as refused:
        read_config(path)
    message = str(refused.value)
    assert message.startswith(f"{path}: ")
    return message.removeprefix(f"{path}: ")


def _without(values: dict, key: str) -> dict:
    return {name: value for name, value in values.items() if name != key}


def test_a_misspelled_key_is_refused(tmp_path: Path) -> None:
    values = {**_without(FILE, "save_video"), "save_vide": True}

    message = _refused(tmp_path, values)

    assert message.startswith("unknown key save_vide. The keys are tracker, ")


@pytest.mark.parametrize("key", sorted(FILE))
def test_every_key_of_the_file_is_needed(tmp_path: Path, key: str) -> None:
    assert _refused(tmp_path, _without(FILE, key)) == f"key {key} is missing."


@pytest.mark.parametrize("key", sorted(FILE["detector"]))
def test_every_key_of_the_detector_is_needed(tmp_path: Path, key: str) -> None:
    values = {**FILE, "detector": _without(FILE["detector"], key)}

    assert _refused(tmp_path, values) == f"detector key {key} is missing."


def test_a_key_that_the_detector_does_not_have_is_refused(tmp_path: Path) -> None:
    values = {**FILE, "detector": {**FILE["detector"], "device": "cpu"}}

    assert _refused(tmp_path, values).startswith("unknown detector key device.")


@pytest.mark.parametrize(
    "key, value, expected",
    [
        ("save_video", "no", "true or false"),
        ("save_video", 0, "true or false"),
        ("save_video_path", None, "a path"),
        ("save_video_encoder", "h264", "mp4v or nvenc"),
        ("save_video_encoder", None, "mp4v or nvenc"),
        ("save_video_encoder", 1, "mp4v or nvenc"),
        ("input_video", "", "a path"),
        ("input_video", 5, "a path"),
    ],
)
def test_a_value_of_the_wrong_kind_is_refused(
    tmp_path: Path, key: str, value: object, expected: str
) -> None:
    message = _refused(tmp_path, {**FILE, key: value})

    assert message == f"key {key} is {value!r}; it must be {expected}."


@pytest.mark.parametrize(
    "key, value, expected",
    [
        ("score_thr", "0.4", "a number from 0 to 1"),
        ("score_thr", 1.5, "a number from 0 to 1"),
        ("score_thr", -0.1, "a number from 0 to 1"),
        ("score_thr", True, "a number from 0 to 1"),
        ("model", None, "a path"),
        ("engine", ["a.engine"], "a path"),
    ],
)
def test_a_detector_value_of_the_wrong_kind_is_refused(
    tmp_path: Path, key: str, value: object, expected: str
) -> None:
    values = {**FILE, "detector": {**FILE["detector"], key: value}}

    message = _refused(tmp_path, values)

    assert message == f"detector key {key} is {value!r}; it must be {expected}."


@pytest.mark.parametrize("key", ["checkpoint_path", "config"])
def test_a_config_of_the_mmdetection_detector_is_refused(
    tmp_path: Path, key: str
) -> None:
    values = {**FILE, "detector": {key: "a.pth", "score_thr": 0.4}}

    message = _refused(tmp_path, values)

    assert message.startswith("this is a config of the mmdetection detector.")
    assert "model names the definition file" in message
    assert "engine the file that export.build_engine builds" in message


@pytest.mark.parametrize("section", ["tracker", "detector"])
def test_a_section_without_keys_and_values_is_refused(
    tmp_path: Path, section: str
) -> None:
    message = _refused(tmp_path, {**FILE, section: None})

    assert message == f"{section} must be a list of keys and values."


@pytest.mark.parametrize("content", [None, "a text", [1, 2]])
def test_a_file_without_keys_and_values_is_refused(
    tmp_path: Path, content: object
) -> None:
    assert _refused(tmp_path, content) == "the file must be a list of keys and values."


def test_the_config_of_the_repository_is_accepted() -> None:
    config = read_config(str(ROOT / "inference.yaml"))

    # taken from the folder the program is run in, not from a fixed one
    assert not Path(config.input_video).is_absolute()


def test_the_model_of_the_config_of_the_repository_is_there() -> None:
    """And both programs run it: the C++ version takes no other kind."""
    config = read_config(str(ROOT / "inference.yaml"))

    assert runs_on_gpu(read_model(str(ROOT / config.detector.model)))
