"""Feed detections to `inference.process_frame` and record the boxes it draws.

The output of the tracker is what it gives the user for a frame: the drawn boxes,
each with the id and the class of its track. This includes the predicted boxes of
lost objects and excludes tracks that are no longer drawn.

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


class Feed:
    """Stands in for `detector.Detector` and returns the detections it was given."""

    def __init__(self) -> None:
        self.detector = types.SimpleNamespace(CLASSES=())
        self.detections: tuple = ()

    def detect_image(self, image: np.ndarray | None) -> tuple:
        boxes, labels, scores = self.detections
        return list(boxes.astype(np.float32)), labels, scores.astype(np.float32)


class Session:
    """One video for one tracker: the state that `inference.py` keeps between frames."""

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


def replay(
    inference: types.ModuleType, frames: list[tuple], settings: dict
) -> tuple[list[tuple], str | None]:
    """Run a video; return the output of every frame and the error, if there was one.

    If the tracker raises, the program would stop there: nothing is reported for
    that frame and the ones after it.
    """
    session = Session(inference, settings)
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
    """Import `inference` from a source tree, without its TensorRT detector."""
    stub = types.ModuleType("detector")
    stub.Detector = Feed
    sys.modules["detector"] = stub
    sys.path.insert(0, str(tree))
    module = importlib.import_module("inference")
    if Path(module.__file__).resolve().parent != tree:
        raise SystemExit(f"imported {module.__file__}, expected a file in {tree}")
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
        reported, error = replay(inference, _read_frames(data, scene), args.settings)
        arrays.update(_output_arrays(scene, reported, error))
    np.savez(args.outputs, **arrays)


if __name__ == "__main__":
    main()
