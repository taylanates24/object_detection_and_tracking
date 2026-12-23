"""Run a tracker on synthetic detections and record what it does.

The records are CSV lines without a header. `record` runs `inference.process_frame`:

    input   frame,y1,x1,y2,x2,label,score
    track   T,frame,id,y1,x1,y2,x2,hits,no_losses,label,score
    drawing D,frame,y1,x1,y2,x2,label,score

`record_tracks` runs `tracking.Tracker` on the same inputs:

    track   T,frame,id,y1,x1,y2,x2,label,score,confirmed,lost,age
    shown   D,frame,id,y1,x1,y2,x2,label,score
"""

import contextlib
import importlib
import itertools
import sys
import types
from collections.abc import Iterator, Sequence
from pathlib import Path
from unittest import mock

import numpy as np

from tests.golden.scenes import SCENES, Detection, Scene, Settings
from tracking import Detections, Tracker, TrackerConfig, Tracks

DATA_DIR = Path(__file__).with_name("data")
CLASS_NAMES = tuple(f"class{i}" for i in range(10))
DEFAULT_SETTINGS = Settings()
FPS = 30  # of every golden scene
KEEP_LOST = 0.1  # seconds for which a lost box is shown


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


def import_inference() -> types.ModuleType:
    """Import `inference` without mmdet.

    `inference` imports `detector`, which needs mmdet.
    """
    with _stubbed_modules(("detector",)):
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
    """Write a number with at most three decimals: `100`, `100.25`."""
    return f"{float(value):.3f}".rstrip("0").rstrip(".")


def _track_line(frame: int, track) -> str:
    box = ",".join(_number(value) for value in track.box)
    state = f"{track.hits},{track.no_losses},{track.label},{track.score:.3f}"
    return f"T,{frame},{track.id},{box},{state}"


def _draw_line(frame: int, box: list, label: int, score: float) -> str:
    values = ",".join(_number(value) for value in box)
    return f"D,{frame},{values},{label},{score:.3f}"


def record(
    frames: list[list[Detection]], settings: Settings = DEFAULT_SETTINGS
) -> list[str]:
    """Feed frames to `process_frame`; return a line per track and drawing call."""
    inference = import_inference()
    detector = FakeDetector()
    tracks: list = []
    track_ids = itertools.count()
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
                track_ids,
                colors,
                settings.skip_frame,
                settings.iou_thr,
            )
        lines.extend(_track_line(frame, track) for track in tracks)
        lines.extend(_draw_line(frame, *call) for call in drawn)
    return lines


def _as_arrays(detections: list[Detection]) -> Detections:
    """The arrays `detector.py` would hand over, in float32."""
    boxes = np.array([d[:4] for d in detections], dtype=np.float32).reshape(-1, 4)
    scores = np.array([d.score for d in detections], dtype=np.float32)
    labels = np.array([d.label for d in detections], dtype=np.int32)
    return Detections(boxes, scores, labels)


def _box_fields(tracks: Tracks, row: int) -> str:
    box = ",".join(_number(value) for value in tracks.boxes[row])
    return f"{box},{tracks.labels[row]},{tracks.scores[row]:.3f}"


def _tracker_lines(frame: int, tracks: Tracks) -> list[str]:
    lines = []
    for row, number in enumerate(tracks.ids):
        state = f"{int(tracks.confirmed[row])},{int(tracks.lost[row])}"
        fields = f"{_box_fields(tracks, row)},{state},{_number(tracks.age[row])}"
        lines.append(f"T,{frame},{number},{fields}")
    shown = tracks.visible(KEEP_LOST)
    for row, number in enumerate(shown.ids):
        lines.append(f"D,{frame},{number},{_box_fields(shown, row)}")
    return lines


def record_tracks(
    frames: list[list[Detection]], settings: Settings = DEFAULT_SETTINGS
) -> list[str]:
    """Feed frames to `tracking.Tracker`; return a line per track and shown box.

    The scenes keep their settings: `skip_frame` as it is, and `min_hits` plus one,
    because the new tracker counts the first detection too. The rest is the default.
    """
    tracker = Tracker(TrackerConfig(min_hits=settings.min_hits + 1))
    lines: list[str] = []
    for frame, detections in enumerate(frames):
        run = frame % (settings.skip_frame + 1) == 0
        found = _as_arrays(detections) if run else None
        lines.extend(_tracker_lines(frame, tracker.update(found, 1 / FPS)))
    return lines


def input_path(name: str) -> Path:
    return DATA_DIR / f"{name}.det.csv"


def golden_path(name: str) -> Path:
    return DATA_DIR / f"{name}.golden.csv"


def tracks_path(name: str) -> Path:
    return DATA_DIR / f"{name}.tracks.csv"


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


def record_scene_tracks(name: str) -> list[str]:
    return record_tracks(read_frames(name), SCENES[name].settings)
