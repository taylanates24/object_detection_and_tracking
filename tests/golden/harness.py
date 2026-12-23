"""Run the tracker on synthetic detections and record what it does.

Every frame goes through `inference.process_frame`, so a record also shows what that
function hands to the tracker. The records are CSV lines without a header:

    input   frame,y1,x1,y2,x2,label,score
    track   T,frame,id,y1,x1,y2,x2,label,score,confirmed,lost,age
    shown   D,frame,id,y1,x1,y2,x2,label,score
"""

import contextlib
import importlib
import sys
import types
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np

from tests.golden.scenes import SCENES, Detection, Scene, Settings
from tracking import Tracker, TrackerConfig, Tracks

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


def _number(value: float) -> str:
    """Write a number with at most three decimals: `100`, `100.25`."""
    return f"{float(value):.3f}".rstrip("0").rstrip(".")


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


def record(
    frames: list[list[Detection]], settings: Settings = DEFAULT_SETTINGS
) -> list[str]:
    """Feed frames to `process_frame`; return a line per track and shown box.

    A scene sets `min_hits` and `skip_frame`; the rest is the default of the tracker.
    """
    inference = import_inference()
    detector = FakeDetector()
    tracker = Tracker(TrackerConfig(min_hits=settings.min_hits))
    lines: list[str] = []
    for frame, detections in enumerate(frames):
        detector.detections = detections
        run = frame % (settings.skip_frame + 1) == 0
        found_by = detector if run else None
        tracks = inference.process_frame(None, found_by, tracker, 1 / FPS)
        lines.extend(_tracker_lines(frame, tracks))
    return lines


def input_path(name: str) -> Path:
    return DATA_DIR / f"{name}.det.csv"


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
