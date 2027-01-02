"""`motkit/detection/model.py`: the definition file of a model."""

from pathlib import Path

import pytest
import yaml

from evaluation.runner import ROOT
from motkit.detection.model import ModelSpec, read_model

WIDE = {
    "classes": ["car", "bus"],
    "height": 736,
    "width": 1280,
    "resize": "stretch",
    "pad_value": None,
    "channels": "rgb",
    "divide_by": 255,
    "nms_iou": None,
    "resampling": "pil",
}


def _write(folder: Path, values: dict) -> str:
    path = folder / "model.yaml"
    path.write_text(yaml.safe_dump(values))
    return str(path)


def test_an_input_that_is_not_square_keeps_its_height_and_width(
    tmp_path: Path,
) -> None:
    model = read_model(_write(tmp_path, WIDE))

    assert model == ModelSpec(
        ("car", "bus"), 736, 1280, "stretch", None, "rgb", 255, None, "pil"
    )


def test_the_yolox_file_of_the_repository_states_what_the_checkpoint_takes() -> None:
    model = read_model(str(ROOT / "models" / "yolox_x.yaml"))

    assert model.classes == (
        "pedestrian",
        "rider",
        "car",
        "truck",
        "bus",
        "train",
        "motorcycle",
        "bicycle",
        "traffic light",
        "traffic sign",
    )
    assert (model.height, model.width) == (640, 640)
    assert (model.resize, model.pad_value) == ("letterbox", 114)
    assert model.resampling == "cv2"
    assert (model.channels, model.divide_by, model.nms_iou) == ("bgr", 1, 0.65)


@pytest.mark.parametrize(
    ("name", "size"), [("dfine_s", (640, 640)), ("dfine_s_1280x736", (736, 1280))]
)
def test_the_d_fine_files_of_the_repository_state_what_the_checkpoints_take(
    name: str, size: tuple[int, int]
) -> None:
    model = read_model(str(ROOT / "models" / f"{name}.yaml"))

    assert model.classes == read_model(str(ROOT / "models" / "yolox_x.yaml")).classes
    assert (model.height, model.width) == size
    assert (model.resize, model.resampling, model.pad_value) == ("stretch", "pil", None)
    assert (model.channels, model.divide_by, model.nms_iou) == ("rgb", 255, None)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("classes", []),
        ("classes", ["car", "car"]),
        ("classes", ["car", 3]),
        ("height", 0),
        ("width", 640.0),
        ("resize", "crop"),
        ("resampling", "area"),
        ("pad_value", 300),
        ("channels", "gray"),
        ("divide_by", 0),
        ("nms_iou", 0),
        ("height", True),
    ],
)
def test_a_value_that_makes_no_sense_stops_with_its_key(
    tmp_path: Path, key: str, value: object
) -> None:
    with pytest.raises(SystemExit, match=f"key {key} is"):
        read_model(_write(tmp_path, {**WIDE, key: value}))


def test_a_key_that_is_missing_or_unknown_stops(tmp_path: Path) -> None:
    missing = {key: value for key, value in WIDE.items() if key != "resize"}

    with pytest.raises(SystemExit, match="key resize is missing"):
        read_model(_write(tmp_path, missing))
    with pytest.raises(SystemExit, match="unknown key size"):
        read_model(_write(tmp_path, {**WIDE, "size": 640}))


@pytest.mark.parametrize(("resize", "pad_value"), [("letterbox", None), ("stretch", 0)])
def test_only_a_letterbox_has_a_pad_value(
    tmp_path: Path, resize: str, pad_value: int | None
) -> None:
    values = {**WIDE, "resize": resize, "pad_value": pad_value}

    with pytest.raises(SystemExit, match="pad_value"):
        read_model(_write(tmp_path, values))
