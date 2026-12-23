"""Run `inference.process_frame` on synthetic detections and record what it does.

The records are CSV lines without a header:

    input   frame,y1,x1,y2,x2,label,score
    track   T,frame,id,y1,x1,y2,x2,hits,no_losses,label,score
    drawing D,frame,y1,x1,y2,x2,label,score
"""

import contextlib
import importlib
import sys
import types
from collections import deque
from collections.abc import Iterator, Sequence
from pathlib import Path
from unittest import mock

import numpy as np

from tests.golden.scenes import SCENES, Detection, Scene, Settings

DATA_DIR = Path(__file__).with_name("data")
CLASS_NAMES = tuple(f"class{i}" for i in range(10))
DEFAULT_SETTINGS = Settings()


class FakeDetector:
    """Stands in for `detector.Detector` and returns the same types."""

    def __init__(self) -> None:
        self.detector = types.SimpleNamespace(CLASSES=CLASS_NAMES)
        self.detections: list[Detection] = []

    def detect_image(self, image: np.ndarray) -> tuple:
        boxes = np.array([d[:4] for d in self.detections], dtype=np.float32).reshape(
            -1, 4
        )
        labels = np.array([d.label for d in self.detections], dtype=np.int32)
        scores = np.array([d.score for d in self.detections], dtype=np.float32)
        return list(boxes), labels, scores


@contextlib.contextmanager
def _stubbed_modules(names: Sequence[str]) -> Iterator[None]:
    saved = {name: sys.modules.get(name) for name in names}
    for name in names:
        sys.modules[name] = types.ModuleType(name)
    try:
        yield
    finally:
        for name, module in saved.items():
            if module is None:
                del sys.modules[name]
            else:
                sys.modules[name] = module


def _import_inference() -> types.ModuleType:
    """Import `inference` without mmdet and without a display.

    `inference` imports `detector`, which needs mmdet, and `tkinter`, which it does not use.
    """
    with _stubbed_modules(("detector", "tkinter")):
        sys.modules["detector"].Detector = object
        return importlib.import_module("inference")


@contextlib.contextmanager
def _draw_calls(inference: types.ModuleType) -> Iterator[list]:
    """Collect the box, label and score of every `draw_boxes` call, and still draw."""
    draw_boxes = inference.draw_boxes
    calls: list = []

    def spy(image: np.ndarray, box: list, *args) -> np.ndarray:
        _thickness, _class_names, label, score, _colors = args
        calls.append((list(box), label, score))
        return draw_boxes(image, box, *args)

    with mock.patch.object(inference, "draw_boxes", spy):
        yield calls


def _number(value: float) -> str:
    """Write a whole number as `100` and keep every decimal of the others, as in `100.25`."""
    value = float(value)
    return str(int(value)) if value.is_integer() else repr(value)


def _track_line(frame: int, track) -> str:
    box = ",".join(_number(value) for value in track.box)
    return f"T,{frame},{track.id},{box},{track.hits},{track.no_losses},{track.label},{track.score:.3f}"


def _draw_line(frame: int, box: list, label: int, score: float) -> str:
    values = ",".join(_number(value) for value in box)
    return f"D,{frame},{values},{label},{score:.3f}"


def record(
    frames: list[list[Detection]], settings: Settings = DEFAULT_SETTINGS
) -> list[str]:
    """Feed the frames to `process_frame` and return one line per track and drawing call."""
    inference = _import_inference()
    detector = FakeDetector()
    tracks: list = []
    free_ids = deque(range(30))
    colors = [(0, 0, 0)] * len(CLASS_NAMES)
    image = np.zeros((720, 1280, 3), np.uint8)
    lines: list[str] = []
    for frame, detections in enumerate(frames):
        detector.detections = detections
        with _draw_calls(inference) as drawn:
            inference.process_frame(
                image,
                detector,
                frame,
                settings.max_age,
                settings.min_hits,
                tracks,
                free_ids,
                colors,
                settings.skip_frame,
                settings.iou_thr,
            )
        lines.extend(_track_line(frame, track) for track in tracks)
        lines.extend(_draw_line(frame, *call) for call in drawn)
    return lines


def input_path(name: str) -> Path:
    return DATA_DIR / f"{name}.det.csv"


def golden_path(name: str) -> Path:
    return DATA_DIR / f"{name}.golden.csv"


def read_lines(path: Path) -> list[str]:
    return path.read_text().splitlines()


def _input_line(frame: int, detection: Detection) -> str:
    box = ",".join(f"{value:.4f}" for value in detection[:4])
    return f"{frame},{box},{detection.label},{detection.score:.3f}"


def input_lines(scene: Scene) -> list[str]:
    return [
        _input_line(frame, detection)
        for frame, detections in enumerate(scene.frames())
        for detection in detections
    ]


def _parse_input_line(line: str) -> tuple:
    frame, y1, x1, y2, x2, label, score = line.split(",")
    return int(frame), Detection(
        float(y1), float(x1), float(y2), float(x2), int(label), float(score)
    )


def read_frames(name: str) -> list[list[Detection]]:
    """Read the committed input of a scene, one list of detections per frame."""
    frames: list[list[Detection]] = [[] for _ in range(SCENES[name].frame_count)]
    for line in read_lines(input_path(name)):
        frame, detection = _parse_input_line(line)
        frames[frame].append(detection)
    return frames


def record_scene(name: str) -> list[str]:
    return record(read_frames(name), SCENES[name].settings)
