"""Run the tracker on synthetic detections and record what it does.

Every frame goes through `program.process_frame`, so a record also shows what that
function hands to the tracker. The records are CSV lines without a header:

    input   frame,y1,x1,y2,x2,label,score
    track   T,frame,id,y1,x1,y2,x2,label,score,confirmed,lost,age
    shown   D,frame,id,y1,x1,y2,x2,label,score
"""

import importlib
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from motkit.tracking import Detections, Tracker, TrackerConfig, Tracks
from tests.golden.scenes import SCENES, Detection, Scene, Settings

DATA_DIR = Path(__file__).with_name("data")
CLASS_NAMES = tuple(f"class{i}" for i in range(10))
DEFAULT_SETTINGS = Settings()
FPS = 30  # of every golden scene
KEEP_LOST = 0.1  # seconds for which a lost box is shown


class FakeDetector:
    """Returns the detections it was given, as a detector does."""

    class_names = CLASS_NAMES

    def __init__(self) -> None:
        self.detections: list[Detection] = []

    def detect(self, image: np.ndarray | None) -> Detections:
        boxes = np.array([d[:4] for d in self.detections], dtype=np.float32)
        labels = np.array([d.label for d in self.detections], dtype=np.int32)
        scores = np.array([d.score for d in self.detections], dtype=np.float32)
        return Detections(boxes.reshape(-1, 4), scores, labels)


def import_program() -> types.ModuleType:
    """Import the program, which needs no package of a model."""
    return importlib.import_module("motkit.program")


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
    frames: list[list[Detection]],
    settings: Settings = DEFAULT_SETTINGS,
    make_tracker: Callable[[TrackerConfig], Any] = Tracker,
) -> list[str]:
    """Feed frames to `process_frame`; return a line per track and shown box.

    A scene sets `min_hits` and `skip_frame`; the rest is the default of the tracker.
    """
    program = import_program()
    detector = FakeDetector()
    tracker = make_tracker(TrackerConfig(min_hits=settings.min_hits))
    lines: list[str] = []
    for frame, detections in enumerate(frames):
        detector.detections = detections
        run = frame % (settings.skip_frame + 1) == 0
        found_by = detector if run else None
        tracks = program.process_frame(None, found_by, tracker, 1 / FPS)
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


def record_scene(
    name: str, make_tracker: Callable[[TrackerConfig], Any] = Tracker
) -> list[str]:
    return record(read_frames(name), SCENES[name].settings, make_tracker)
