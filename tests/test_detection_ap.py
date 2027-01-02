"""`evaluation/detection_ap.py` on hand written labels; needs pycocotools and ONNX."""

import json
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

pytest.importorskip("pycocotools")

import onnx  # noqa: E402
from onnx import helper, numpy_helper  # noqa: E402
from pycocotools.coco import COCO  # noqa: E402

from evaluation import detection_ap  # noqa: E402

NAMES = ("bus", "car")  # the model orders them unlike the labels
BUS, CAR = 7, 3  # category ids of the labels
# image id: the boxes of it, as category and x, y, width, height
TRUTH = {
    1: [(CAR, [10, 10, 20, 20]), (BUS, [60, 10, 30, 30])],
    2: [(CAR, [50, 50, 20, 20])],
}


def _labels(folder: Path, name: str = "holdout.json", source: str = "train") -> Path:
    annotations = [
        {"image_id": image, "category_id": category, "bbox": box}
        for image, boxes in TRUTH.items()
        for category, box in boxes
    ]
    for number, annotation in enumerate(annotations, start=1):
        width, height = annotation["bbox"][2:]
        annotation.update(id=number, area=width * height, iscrowd=0)
    content = {
        "info": {"source": source},
        "categories": [{"id": CAR, "name": "car"}, {"id": BUS, "name": "bus"}],
        "images": [
            {"id": image, "file_name": f"{image}.png", "width": 100, "height": 100}
            for image in TRUTH
        ],
        "annotations": annotations,
    }
    path = folder / name
    path.write_text(json.dumps(content))
    return path


def _results(boxes: dict[int, list]) -> list[dict]:
    return [
        {"image_id": image, "category_id": category, "bbox": box, "score": 0.9}
        for image, found in boxes.items()
        for category, box in found
    ]


def _scores(tmp_path: Path, found: dict[int, list]) -> dict[str, float]:
    labels = COCO(str(_labels(tmp_path)))
    ids = detection_ap.category_ids(labels, NAMES)
    return detection_ap.average_precision(labels, _results(found), ids, NAMES)


def test_the_boxes_of_the_labels_score_one(tmp_path: Path) -> None:
    scores = _scores(tmp_path, TRUTH)

    assert scores == pytest.approx({"AP": 1, "AP50": 1, "bus": 1, "car": 1})


def test_a_missed_car_halves_the_precision_of_cars_only(tmp_path: Path) -> None:
    scores = _scores(tmp_path, {1: TRUTH[1]})

    # recall 0.5 at precision 1 covers 51 of the 101 recall points of COCO
    assert scores["car"] == pytest.approx(51 / 101)
    assert scores["bus"] == pytest.approx(1)
    assert scores["AP50"] == pytest.approx((1 + 51 / 101) / 2)


def _averages(scores: dict[str, float], *without: str) -> list[str]:
    """The lines of `report` that are not of one class."""
    lines = detection_ap.report(scores, NAMES, without)
    return [line.strip() for line in lines if "class" in line]


def test_the_ap_without_a_class_is_the_one_of_the_others(tmp_path: Path) -> None:
    scores = _scores(tmp_path, {1: TRUTH[1]})
    labels = COCO(str(tmp_path / "holdout.json"))
    cars = detection_ap.average_precision(
        labels, _results({1: TRUTH[1]}), [CAR], ["car"]
    )

    assert _averages(scores, "bus") == [
        "AP: 75.25 (2 classes)",
        "AP50: 75.25 (2 classes)",
        f"AP without bus: {100 * cars['AP']:.2f} (1 class)",
    ]
    assert _averages(scores) == _averages(scores, "bus")[:2]


def test_a_class_without_a_label_is_not_counted(tmp_path: Path) -> None:
    path = _labels(tmp_path)
    content = json.loads(path.read_text())
    content["annotations"] = [
        one for one in content["annotations"] if one["category_id"] == CAR
    ]
    path.write_text(json.dumps(content))
    labels = COCO(str(path))
    scores = detection_ap.average_precision(labels, _results(TRUTH), [BUS, CAR], NAMES)

    assert _averages(scores, "bus") == [
        "AP: 100.00 (1 class)",
        "AP50: 100.00 (1 class)",
        "AP without bus: 100.00 (1 class)",
    ]
    assert _averages(scores, "bus", "car")[2] == "AP without bus, car: nan (0 classes)"


def test_a_class_to_leave_out_that_the_model_lacks_stops() -> None:
    detection_ap.check_without(["bus"], NAMES)
    with pytest.raises(SystemExit, match="no class train. It has bus, car"):
        detection_ap.check_without(["bus", "train"], NAMES)


def test_a_model_class_that_the_labels_lack_stops(tmp_path: Path) -> None:
    labels = COCO(str(_labels(tmp_path)))

    with pytest.raises(SystemExit, match="no category train"):
        detection_ap.category_ids(labels, ("car", "train"))


@pytest.mark.parametrize(
    ("name", "source"), [("holdout.json", "val"), ("det_val.json", "train")]
)
def test_the_official_validation_labels_need_the_flag(
    tmp_path: Path, name: str, source: str
) -> None:
    path = _labels(tmp_path, name, source)
    labels = COCO(str(path))

    with pytest.raises(SystemExit, match="official validation"):
        detection_ap.check_labels(path, labels, official_val=False)
    detection_ap.check_labels(path, labels, official_val=True)


def _constant_model(
    path: Path, boxes: list[list[float]], scores: list[list[float]]
) -> None:
    """An ONNX model that finds the same boxes in every image."""
    outputs = {
        "boxes": np.array([boxes], dtype=np.float32),
        "scores": np.array([scores], dtype=np.float32),
    }
    graph = helper.make_graph(
        [
            helper.make_node(
                "Constant", [], [name], value=numpy_helper.from_array(value)
            )
            for name, value in outputs.items()
        ],
        "constant",
        [helper.make_tensor_value_info("images", 1, [1, 3, 64, 64])],
        [
            helper.make_tensor_value_info(name, 1, value.shape)
            for name, value in outputs.items()
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
    model.ir_version = 10
    onnx.save(model, path)


def test_the_command_runs_the_model_on_the_images(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    labels = _labels(tmp_path)
    for image in TRUTH:
        cv2.imwrite(str(tmp_path / f"{image}.png"), np.zeros((100, 100, 3), np.uint8))
    definition = tmp_path / "model.yaml"
    values = dict(classes=list(NAMES), height=64, width=64, resize="letterbox")
    values.update(pad_value=114, channels="bgr", divide_by=1, nms_iou=0.65)
    values.update(resampling="cv2")
    definition.write_text(yaml.safe_dump(values))
    # x 6.4..19.2 of an input 0.64 times the image: the car at x, y 10, 20 by 20
    _constant_model(tmp_path / "m.onnx", [[6.4, 6.4, 19.2, 19.2]], [[0.0, 0.8]])

    detection_ap.main(
        ["--model", str(definition), "--onnx", str(tmp_path / "m.onnx")]
        + ["--labels", str(labels), "--images", str(tmp_path), "--without", "bus"]
    )

    printed = capsys.readouterr().out
    assert "bus: 0.0" in printed
    assert "car: 50.5" in printed  # the car of image 1, not the one of image 2
    assert " AP: 25.25 (2 classes)" in printed
    assert "AP without bus: 50.50 (1 class)" in printed


def test_an_engine_file_is_run_with_tensorrt(monkeypatch: pytest.MonkeyPatch) -> None:
    stub = types.ModuleType("motkit.detection.trt_engine")
    stub.TrtEngine = lambda path: ("TensorRT", path)
    monkeypatch.setitem(sys.modules, "motkit.detection.trt_engine", stub)

    assert detection_ap.load_engine(None, "m.engine") == ("TensorRT", "m.engine")


@pytest.mark.parametrize(
    ("flags", "bus"), [([], "0.00"), (["--several-classes"], "100.00")]
)
def test_a_box_is_a_bus_too_only_with_several_classes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
    flags: list[str],
    bus: str,
) -> None:
    labels = _labels(tmp_path)
    for image in TRUTH:
        cv2.imwrite(str(tmp_path / f"{image}.png"), np.zeros((100, 100, 3), np.uint8))
    definition = tmp_path / "model.yaml"
    values = dict(classes=list(NAMES), height=64, width=64, resize="stretch")
    values.update(pad_value=None, channels="rgb", divide_by=255, nms_iou=None)
    values.update(resampling="pil")
    definition.write_text(yaml.safe_dump(values))
    # the bus of image 1 is a car by a little more; the second box is nothing
    boxes = [[38.4, 6.4, 57.6, 25.6], [0, 0, 1, 1]]
    _constant_model(tmp_path / "m.onnx", boxes, [[0.6, 0.8], [0, 0]])

    detection_ap.main(
        ["--model", str(definition), "--onnx", str(tmp_path / "m.onnx")]
        + ["--labels", str(labels), "--images", str(tmp_path), *flags]
    )

    assert f"bus: {bus}" in capsys.readouterr().out


def test_an_image_that_cannot_be_read_stops(tmp_path: Path) -> None:
    labels = COCO(str(_labels(tmp_path)))

    with pytest.raises(SystemExit, match="cannot read"):
        detection_ap.find_objects(None, labels, tmp_path, [BUS, CAR])
