"""Feed detections to `process_frame` of the program and record the boxes it shows.

The output of the tracker is what it gives the user for a frame: the drawn boxes,
each with the id and the class of its track. This includes the predicted boxes of
lost objects and excludes tracks that are no longer drawn.

A tree whose `process_frame` takes a tracker returns the tracks, and the boxes it
draws are the `visible` ones. The first tracker, at `v0-legacy`, draws inside
`process_frame`, so its boxes are taken from the calls of `draw_boxes`.

The program is `motkit/program.py`, and in older trees `inference.py`.

Only NumPy and syntax that Python 3.8 accepts, so that a tree which needs that
version, such as `v0-legacy`, can be run with this file as a script:

    python replay.py --inputs IN.npz --tree TREE --outputs OUT.npz --settings JSON
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import itertools
import json
import sys
import types
from collections import deque
from pathlib import Path
from unittest import mock

import numpy as np

ID_POOL = 30  # `v0-legacy` hands out ids from a pool of this size


def id_source(inference: types.ModuleType) -> object:
    """Return what `process_frame` takes the ids of new tracks from."""
    if "track_id_list" in inspect.signature(inference.process_frame).parameters:
        return deque(range(ID_POOL))
    return itertools.count()


def beside(program: types.ModuleType, name: str) -> types.ModuleType:
    """Import a module of the tree that lies beside its program."""
    package = program.__package__  # "motkit", or "" for `inference.py`
    return importlib.import_module(f"{package}.{name}" if package else name)


class Feed:
    """Stands in for the detector of a tree and returns the detections it was given.

    Older trees call `detect_image`, later ones `detect`.
    """

    class_names: tuple = ()

    def __init__(self) -> None:
        self.detector = types.SimpleNamespace(CLASSES=self.class_names)
        self.detections: tuple = ()
        self.pack: object = None  # `Detections` of the tree, if it has `detect`

    def detect_image(self, image: np.ndarray | None) -> tuple:
        boxes, labels, scores = self.detections
        return list(boxes.astype(np.float32)), labels, scores.astype(np.float32)

    def detect(self, image: np.ndarray | None) -> object:
        boxes, labels, scores = self.detections
        return self.pack(boxes.astype(np.float32), scores.astype(np.float32), labels)


def settings_reader(inference: types.ModuleType) -> object:
    """Return `read_settings` of a tree; later trees keep it in `config.py`."""
    reader = getattr(inference, "read_settings", None)
    return reader or beside(inference, "config").read_settings


class TrackerSession:
    """One video for a tree whose `process_frame` takes a tracker."""

    def __init__(
        self, inference: types.ModuleType, settings: dict, fps: float = 30.0
    ) -> None:
        section = {key: value for key, value in settings.items() if key != "score_thr"}
        self.inference = inference
        self.settings = settings_reader(inference)(section, "settings")
        self.tracker = inference.Tracker(self.settings.tracker)
        self.dt = 1 / fps
        self.feed = Feed()
        self.feed.pack = beside(inference, "tracking").Detections

    def step(self, number: int, detections: tuple) -> tuple:
        """Process one frame; return the ids, boxes and classes that are shown."""
        self.feed.detections = detections
        detector = self.feed if self.settings.detects_on(number) else None
        tracks = self.inference.process_frame(None, detector, self.tracker, self.dt)
        shown = tracks.visible(self.settings.keep_lost)
        return shown.ids, shown.boxes, shown.labels


class Session:
    """One video for the first tracker: what `inference.py` kept between frames."""

    def __init__(self, inference: types.ModuleType, settings: dict) -> None:
        self.inference = inference
        self.settings = settings
        self.feed = Feed()
        self.tracks: list = []
        self.track_ids = id_source(inference)

    def step(self, number: int, detections: tuple) -> tuple:
        """Process one frame; return the ids, boxes and classes that were drawn."""
        self.feed.detections = detections
        drawn: list = []

        def keep(image: np.ndarray | None, box: list, *args) -> np.ndarray | None:
            drawn.append(box)
            return image

        with mock.patch.object(self.inference, "draw_boxes", keep):
            self.inference.process_frame(
                None,
                self.feed,
                number,
                self.settings["max_age"],
                self.settings["min_hits"],
                self.tracks,
                self.track_ids,
                [],
                self.settings["skip_frame"],
                self.settings["iou_thr"],
            )
        # `draw_boxes` gets the box of a track itself, which tells which track it is
        by_box = {id(track.box): track for track in self.tracks}
        shown = [by_box[id(box)] for box in drawn]
        ids = np.array([track.id for track in shown], dtype=int)
        boxes = np.array([track.box for track in shown], dtype=float)
        labels = np.array([track.label for track in shown], dtype=int)
        return ids, boxes.reshape(-1, 4), labels


def new_session(inference: types.ModuleType, settings: dict, fps: float) -> object:
    """Return the session that fits `process_frame` of the tree."""
    if "tracker" in inspect.signature(inference.process_frame).parameters:
        return TrackerSession(inference, settings, fps)
    return Session(inference, settings)


def replay(
    inference: types.ModuleType, frames: list[tuple], settings: dict, fps: float = 30.0
) -> tuple[list[tuple], str | None]:
    """Run a video; return the output of every frame and the error, if there was one.

    If the tracker raises, the program would stop there: nothing is reported for
    that frame and the ones after it.
    """
    session = new_session(inference, settings, fps)
    nothing = (np.zeros(0, dtype=int), np.zeros((0, 4)), np.zeros(0, dtype=int))
    reported: list = []
    for number, detections in enumerate(frames):
        try:
            reported.append(session.step(number, detections))
        except Exception as error:
            reported += [nothing] * (len(frames) - number)
            return reported, f"{type(error).__name__} in frame {number}"
    return reported, None


def load_inference(tree: Path) -> types.ModuleType:
    """Import the program of a source tree, without its TensorRT detector."""
    stub = types.ModuleType("detector")
    stub.Detector = Feed
    sys.modules["detector"] = stub
    sys.path.insert(0, str(tree))
    program = tree / "motkit" / "program.py"
    if program.is_file():
        module = importlib.import_module("motkit.program")
    else:
        program = tree / "inference.py"
        module = importlib.import_module("inference")
    if Path(module.__file__).resolve() != program.resolve():
        raise SystemExit(f"imported {module.__file__}, expected {program}")
    return module


def _read_frames(data: np.lib.npyio.NpzFile, scene: str) -> list[tuple]:
    boxes, labels, scores, offsets = (
        data[f"{scene}/{field}"] for field in ("boxes", "labels", "scores", "offsets")
    )
    spans = [slice(start, end) for start, end in zip(offsets[:-1], offsets[1:])]
    return [(boxes[span], labels[span], scores[span]) for span in spans]


def _output_arrays(scene: str, reported: list, error: str | None) -> dict:
    ids, boxes, labels = (np.concatenate(part) for part in zip(*reported))
    return {
        f"{scene}/ids": ids,
        f"{scene}/boxes": boxes,
        f"{scene}/labels": labels,
        f"{scene}/offsets": np.cumsum([0] + [len(frame[0]) for frame in reported]),
        f"{scene}/error": np.array(error or ""),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("inputs", "tree", "outputs"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--settings", type=json.loads, required=True)
    args = parser.parse_args()
    inference = load_inference(args.tree.resolve())
    data = np.load(args.inputs)
    arrays: dict = {}
    for scene in data["scenes"]:
        frames, fps = _read_frames(data, scene), float(data[f"{scene}/fps"])
        reported, error = replay(inference, frames, args.settings, fps)
        arrays.update(_output_arrays(scene, reported, error))
    np.savez(args.outputs, **arrays)


if __name__ == "__main__":
    main()
