"""Run the detector of `models/dfine_s.yaml` with the trained model.

The model is not in the repository: `SORT_GOLDEN_MODEL` names the downloaded file,
and `tests/golden/data/model/` holds its address and its checksum. The pictures of
that folder are run one by one. The sequence is a window that moves over one of
them, run through `program.process_frame` as the program runs a video.
"""

import hashlib
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from motkit import program
from motkit.detection.detector import ModelDetector
from motkit.detection.model import read_model
from motkit.tracking import Tracker
from tests.golden.model.compare import Boxes, Record
from tests.golden.model.records import DATA_DIR

MODEL_VARIABLE = "SORT_GOLDEN_MODEL"
MODEL_FILE = Path(__file__).parents[3] / "models" / "dfine_s.yaml"
CHECKSUM_FILE = DATA_DIR / "model.sha256"  # in the format of sha256sum
PICTURES_DIR = DATA_DIR / "images"
SCORE_THR = 0.4

# The sequence: a window of 1280x720 pixels over a larger picture.
SEQUENCE_PICTURE = "night.jpg"
FRAMES = 40
FPS = 30
WINDOW = (720, 1280)  # height, width
START = (230, 0)  # y, x of the window in the first frame
STEP = (4, 12)  # y, x, pixels a frame


def picture_names() -> list[str]:
    return sorted(path.name for path in PICTURES_DIR.glob("*.jpg"))


def read_picture(name: str) -> np.ndarray:
    image = cv2.imread(str(PICTURES_DIR / name))
    if image is None:
        raise ValueError(f"cannot read the picture {name}")
    return image


def check_model(path: str) -> None:
    """Raise if the file is not the model that the records were made with."""
    expected = CHECKSUM_FILE.read_text().split()[0]
    with open(path, "rb") as file:
        found = hashlib.file_digest(file, "sha256").hexdigest()
    if found != expected:
        raise ValueError(f"{path} has sha256 {found}, not {expected}")


def load_detector(path: str, score_thr: float = SCORE_THR) -> ModelDetector:
    """Return the detector of the checked model file, run with ONNX Runtime."""
    from export.onnx_engine import OnnxEngine  # needs ONNX Runtime

    check_model(path)
    return ModelDetector(read_model(str(MODEL_FILE)), OnnxEngine(path), score_thr)


def record_picture(detector: program.Detector, name: str) -> Boxes:
    found = detector.detect(read_picture(name))
    ids = np.zeros(len(found.labels), dtype=int)
    return Boxes(ids, found.labels, found.scores, found.boxes)


def frames() -> Iterator[np.ndarray]:
    """Yield the frames of the sequence."""
    picture = read_picture(SEQUENCE_PICTURE)
    height, width = WINDOW
    for number in range(FRAMES):
        y, x = (start + number * step for start, step in zip(START, STEP, strict=True))
        frame = picture[y : y + height, x : x + width]
        if frame.shape[:2] != WINDOW:
            raise ValueError(f"frame {number} of the sequence leaves the picture")
        yield frame


def record_frames(detector: program.Detector) -> Record:
    """Return the detections of every frame of the sequence."""
    record = {}
    for number, frame in enumerate(frames()):
        found = detector.detect(frame)
        ids = np.zeros(len(found.labels), dtype=int)
        record[f"frame_{number:02d}"] = Boxes(
            ids, found.labels, found.scores, found.boxes
        )
    return record


def record_sequence(detector: program.Detector) -> Record:
    """Return the tracks that the program would show, frame by frame."""
    tracker = Tracker()
    record = {}
    for number, frame in enumerate(frames()):
        tracks = program.process_frame(frame, detector, tracker, 1 / FPS).visible()
        record[f"frame_{number:02d}"] = Boxes(
            tracks.ids, tracks.labels, tracks.scores, tracks.boxes
        )
    return record
