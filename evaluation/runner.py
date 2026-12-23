"""Measure the accuracy of the tracker on every synthetic scene.

    python -m evaluation.runner
    python -m evaluation.runner --tree TREE --python PYTHON
    python -m evaluation.runner --new

The first form measures the program of this repository. The second one measures that
of another source tree with its own interpreter, for example the `v0-legacy` tag with
a Python 3.8 environment of `requirements-legacy.txt`. The tracker settings are those
of the `inference.yaml` of the measured tree; the score threshold, which decides the
input, is always that of this repository. The third form measures `tracking.Tracker`
with its own default settings; only the score threshold and `skip_frame` are read
from `inference.yaml`.
"""

import argparse
import json
import subprocess
import tempfile
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import NamedTuple

import numpy as np
import yaml

from evaluation.metrics import Counts, Frame, count
from evaluation.replay import replay
from evaluation.scenes import SCENES, Scene, Truth, detections, input_digest, truth
from tests.golden.harness import import_inference
from tracking import Detections, Tracker

ROOT = Path(__file__).resolve().parents[1]
SCORES = ("HOTA", "DetA", "AssA", "IDF1", "MOTA")  # fractions, averaged in "mean"
DECIMALS = 6
KEEP_LOST = 0.1  # seconds for which `tracking.Tracker` shows a lost box

Outputs = dict[str, tuple[list, str | None]]  # per scene: the output and the error
Replayer = Callable[[dict[str, list], dict], Outputs]


class Prepared(NamedTuple):
    true: list[Truth]
    inputs: list[tuple]  # per frame: boxes, labels and scores above the threshold
    digest: str


def _config(tree: Path) -> dict:
    with open(tree / "inference.yaml") as file:
        return yaml.safe_load(file)


def load_settings(tree: Path = ROOT) -> dict:
    """Return the tracker settings of `tree` and the score threshold of this one."""
    score_thr = _config(ROOT)["detector"]["score_thr"]
    return {**_config(tree)["tracker"], "score_thr": score_thr}


def prepare(scene: Scene, score_thr: float) -> Prepared:
    """Generate a scene and drop the detections that `detector.py` would drop."""
    true = truth(scene)
    found = detections(scene, true)
    inputs = []
    for boxes, labels, scores in found:
        keep = scores.astype(np.float32) > score_thr
        inputs.append((boxes[keep], labels[keep], scores[keep]))
    return Prepared(true, inputs, input_digest(true, found))


def _in_this_python(scenes: dict[str, list], settings: dict) -> Outputs:
    inference = import_inference()
    return {
        name: replay(inference, frames, settings, SCENES[name].fps)
        for name, frames in scenes.items()
    }


def follow(frames: list[tuple], fps: float, skip_frame: int) -> tuple[list, str | None]:
    """Run `tracking.Tracker` on one video; return what it shows in every frame."""
    tracker = Tracker()
    reported = []
    for number, (boxes, labels, scores) in enumerate(frames):
        found = None
        if number % (skip_frame + 1) == 0:
            # `detector.py` returns float32
            found = Detections(boxes.astype(np.float32), scores, labels)
        shown = tracker.update(found, 1 / fps).visible(KEEP_LOST)
        reported.append((shown.ids, shown.boxes, shown.labels))
    return reported, None


def _with_new_tracker(scenes: dict[str, list], settings: dict) -> Outputs:
    return {
        name: follow(frames, SCENES[name].fps, settings["skip_frame"])
        for name, frames in scenes.items()
    }


def _input_arrays(scene: str, frames: list[tuple]) -> dict:
    boxes, labels, scores = (np.concatenate(part) for part in zip(*frames, strict=True))
    offsets = np.cumsum([0] + [len(frame[0]) for frame in frames])
    return {
        f"{scene}/boxes": boxes,
        f"{scene}/labels": labels,
        f"{scene}/scores": scores,
        f"{scene}/offsets": offsets,
    }


def _read_output(data: np.lib.npyio.NpzFile, scene: str) -> tuple[list, str | None]:
    ids, boxes, labels, offsets = (
        data[f"{scene}/{name}"] for name in ("ids", "boxes", "labels", "offsets")
    )
    spans = [
        slice(start, end) for start, end in zip(offsets[:-1], offsets[1:], strict=True)
    ]
    error = str(data[f"{scene}/error"]) or None
    return [(ids[span], boxes[span], labels[span]) for span in spans], error


def in_tree(
    tree: Path,
    python: str,
    scenes: dict[str, list],
    settings: dict,
    fps: dict[str, float],
) -> Outputs:
    """Run `replay.py` with another interpreter on the tracker of another tree."""
    arrays = {"scenes": np.array(list(scenes))}
    for name, frames in scenes.items():
        arrays.update(_input_arrays(name, frames))
        arrays[f"{name}/fps"] = np.array(fps[name])
    with tempfile.TemporaryDirectory() as folder:
        inputs, outputs = Path(folder, "inputs.npz"), Path(folder, "outputs.npz")
        np.savez(inputs, **arrays)
        script = Path(__file__).with_name("replay.py")
        command = [python, "-B", str(script), "--inputs", str(inputs)]
        command += ["--tree", str(tree), "--outputs", str(outputs)]
        command += ["--settings", json.dumps(settings)]
        subprocess.run(command, check=True)
        data = np.load(outputs)
        return {name: _read_output(data, name) for name in scenes}


def _rounded(scores: dict) -> dict:
    return {
        name: round(value, DECIMALS) if isinstance(value, float) else value
        for name, value in scores.items()
    }


def _score(true: list[Truth], reported: list) -> Counts:
    return count(
        [
            Frame(objects.ids, objects.boxes, ids, boxes)
            for objects, (ids, boxes, _) in zip(true, reported, strict=True)
        ]
    )


def measure(replayer: Replayer = _in_this_python, tree: Path = ROOT) -> dict:
    """Run every scene and return what `baseline.json` records.

    `tree` is where the tracker settings are read from.
    """
    settings = load_settings(tree)
    prepared = {
        name: prepare(scene, settings["score_thr"]) for name, scene in SCENES.items()
    }
    outputs = replayer(
        {name: scene.inputs for name, scene in prepared.items()}, settings
    )
    scenes, total = {}, Counts()
    for name, (reported, error) in outputs.items():
        counts = _score(prepared[name].true, reported)
        total += counts
        scenes[name] = {
            "input_sha256": prepared[name].digest,
            "error": error,
            **_rounded(counts.scores()),
        }
    mean = {
        score: float(np.mean([scene[score] for scene in scenes.values()]))
        for score in SCORES
    }
    return {
        "settings": settings,
        "scenes": scenes,
        "total": _rounded(total.scores()),
        "mean": _rounded(mean),
    }


def table(report: dict) -> str:
    """Return the report as a Markdown table, with the scores in percent."""
    lines = ["| Scene | HOTA | IDF1 | MOTA | Error |", "|---|---|---|---|---|"]
    rows = {**report["scenes"], "**total**": report["total"]}
    rows["**mean**"] = report["mean"]
    for name, row in rows.items():
        scores = " | ".join(f"{100 * row[key]:.1f}" for key in ("HOTA", "IDF1", "MOTA"))
        lines.append(f"| {name} | {scores} | {row.get('error') or ''} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tree", type=Path, help="measure the tracker of this tree")
    parser.add_argument("--python", help="the interpreter for --tree")
    parser.add_argument("--new", action="store_true", help="measure tracking.Tracker")
    args = parser.parse_args()
    if (args.tree is None) != (args.python is None):
        parser.error("--tree and --python belong together")
    if args.new and args.tree is not None:
        parser.error("--new measures the tracker of this tree only")
    replayer, tree = _with_new_tracker if args.new else _in_this_python, ROOT
    if args.tree is not None:
        tree = args.tree.resolve()
        fps = {name: scene.fps for name, scene in SCENES.items()}
        replayer = partial(in_tree, tree, args.python, fps=fps)
    print(table(measure(replayer, tree)))


if __name__ == "__main__":
    main()
