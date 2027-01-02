"""`motkit/detection/detector.py`, with an engine that stands in for a model."""

import numpy as np
import pytest

from motkit.detection.detector import ModelDetector, batch_hint
from motkit.detection.model import ModelSpec
from motkit.program import Detector, process_frame
from motkit.tracking import Tracker

# 32 high, 64 wide: a swap of the two changes the input and the boxes
MODEL = ModelSpec(("car", "bus"), 32, 64, "letterbox", 114, "bgr", 1, 0.65, "cv2")


class OneBus:
    """Sees a bus at x 8..16 and y 4..8 of its input."""

    def __init__(self) -> None:
        self.seen: list[tuple[int, ...]] = []

    def __call__(self, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.seen.append(images.shape)
        boxes = np.array([[[8, 4, 16, 8]]], dtype=np.float32)
        return boxes, np.array([[[0.1, 0.9]]], dtype=np.float32)


def test_an_image_goes_through_the_engine_and_its_box_comes_back() -> None:
    engine = OneBus()
    detector: Detector = ModelDetector(MODEL, engine, score_thr=0.4)

    found = detector.detect(np.zeros((100, 400, 3), dtype=np.uint8))

    assert engine.seen == [(1, 3, 32, 64)]
    # the image is 0.16 times as large in the input: y1, x1, y2, x2
    np.testing.assert_allclose(found.boxes, [[25, 50, 50, 100]])
    assert found.labels.tolist() == [1]
    assert detector.class_names == ("car", "bus")


class TwoBoxes:
    """Sees one box that may be a car or a bus, and one that is neither."""

    def __call__(self, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        boxes = np.array([[[8, 4, 16, 8], [0, 0, 4, 4]]], dtype=np.float32)
        return boxes, np.array([[[0.6, 0.9], [0, 0]]], dtype=np.float32)


def test_a_box_can_be_a_detection_of_both_classes() -> None:
    detector = ModelDetector(MODEL, TwoBoxes(), 0.4, several_classes=True)

    found = detector.detect(np.zeros((32, 64, 3), dtype=np.uint8))

    assert found.labels.tolist() == [0, 1]
    assert found.scores.tolist() == pytest.approx([0.6, 0.9])


class TwoOnOneBus:
    """Sees one bus twice, in two boxes with an IoU of 8/9."""

    def __call__(self, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        boxes = np.array([[[8, 4, 16, 8], [8, 4, 17, 8]]], dtype=np.float32)
        return boxes, np.array([[[0, 0.9], [0, 0.8]]], dtype=np.float32)


@pytest.mark.parametrize(("nms_iou", "scores"), [(0.65, [0.9]), (None, [0.9, 0.8])])
def test_the_model_file_says_how_boxes_suppress_each_other(
    nms_iou: float | None, scores: list[float]
) -> None:
    detector = ModelDetector(MODEL._replace(nms_iou=nms_iou), TwoOnOneBus(), 0.4)

    found = detector.detect(np.zeros((32, 64, 3), dtype=np.uint8))

    assert found.scores.tolist() == pytest.approx(scores)


def test_the_tracker_follows_what_the_detector_finds() -> None:
    detector = ModelDetector(MODEL, OneBus(), score_thr=0.4)
    tracker = Tracker()
    frame = np.zeros((100, 400, 3), dtype=np.uint8)

    for _ in range(3):
        tracks = process_frame(frame, detector, tracker, 0.1)

    assert tracks.visible(0.1).ids.tolist() == [0]
    np.testing.assert_allclose(tracks.visible(0.1).boxes, [[25, 50, 50, 100]])


def test_a_model_of_another_number_of_classes_is_refused() -> None:
    detector = ModelDetector(MODEL._replace(classes=("car",)), OneBus(), 0.4)

    with pytest.raises(ValueError, match="2 scores for a box"):
        detector.detect(np.zeros((32, 64, 3), dtype=np.uint8))


@pytest.mark.parametrize("shape", [(), (1, 3, 8, 8)])
def test_an_engine_of_one_image_needs_no_word_on_batches(shape: tuple) -> None:
    assert batch_hint(shape) == ""


def test_an_engine_of_a_batch_is_said_to_be_for_the_cpp_version() -> None:
    assert "C++ version only" in batch_hint((4, 3, 8, 8))
