"""Measure a tracker on BDD100K MOT labels, with detections of a model or made ones.

    python -m evaluation.bdd100k_eval run --labels DIR --detections DIR --out A.json
    python -m evaluation.bdd100k_eval run --labels DIR --noise normal --out A.json
    python -m evaluation.bdd100k_eval compare A.json B.json

DIR of `--labels` holds one label file per video, and `--videos` can name a list of
them, one name per line. `run` measures the tracker of the program, and with `--tree`
and `--python` that of another source tree.

`--detections` names a folder that `evaluation.detect_videos` wrote; the tracker gets
the detections with a score above `score_thr`. `--noise` makes the detections from the
labels instead: then the scores compare trackers with each other and say nothing about
the accuracy of the program on video.

The settings are those of `inference.yaml`. `--settings` names a JSON file whose keys,
those of its `tracker` section and `score_thr`, replace them.

Outputs hold numbers derived from the labels: keep them out of the repository.
"""

import argparse
import datetime
import hashlib
import json
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields
from functools import partial
from pathlib import Path

import numpy as np
import scipy

from evaluation.bdd100k import (
    PROFILES,
    check_split,
    noisy_detections,
    read_video,
    video_counts,
)
from evaluation.bootstrap import ALL, COUNTS, METRICS, paired_difference, scores
from evaluation.detection_files import commit, digest, read_meta
from evaluation.detection_files import read_video as detected
from evaluation.metrics import Counts
from evaluation.replay import replay
from evaluation.runner import ROOT, in_tree, load_settings
from motkit.config import read_settings
from tests.golden.harness import import_program

SEEDS = {"normal": 0, "hard": 1000}  # plus the position of the video in the list


def _prepare(path: Path, profile: str, position: int) -> tuple[list, list]:
    """Return the labels of a video and the detections made from them."""
    frames = read_video(path)
    found = noisy_detections(frames, PROFILES[profile], SEEDS[profile] + position)
    return frames, [tuple(detections) for detections in found]


def _from_files(path: Path, folder: Path, score_thr: float) -> tuple[list, list]:
    """Return the labels of a video and its detections above the threshold."""
    frames = read_video(path)
    found = detected(folder, path.stem)
    if len(found) != len(frames):
        raise SystemExit(
            f"{path.stem}: {len(found)} frames of detections for {len(frames)} "
            "frames of labels"
        )
    inputs = []
    for boxes, scores_, labels in found:
        keep = scores_ > score_thr
        inputs.append((boxes[keep], labels[keep], scores_[keep]))
    return frames, inputs


def _inputs(job: tuple, args: argparse.Namespace, settings: dict) -> tuple[list, list]:
    position, path = job
    if args.detections is None:
        return _prepare(path, args.noise, position)
    return _from_files(path, args.detections, settings["score_thr"])


def _measure(job: tuple, args: argparse.Namespace, settings: dict) -> dict:
    """Run one video in this process."""
    path = job[1]
    frames, inputs = _inputs(job, args, settings)
    reported, error = replay(import_program(), inputs, settings, args.fps)
    return _video(path.stem, frames, reported, error)


def _video(name: str, frames: list, reported: list, error: str | None) -> dict:
    counts = video_counts(frames, reported)
    return {"name": name, "frames": len(frames), "error": error, "counts": counts}


def _in_other_tree(
    paths: list[Path], args: argparse.Namespace, settings: dict
) -> list[dict]:
    prepared = {p.stem: _inputs((i, p), args, settings) for i, p in enumerate(paths)}
    inputs = {name: found for name, (_, found) in prepared.items()}
    fps = dict.fromkeys(inputs, args.fps)
    outputs = in_tree(args.tree.resolve(), args.python, inputs, settings, fps)
    return [_video(name, prepared[name][0], *outputs[name]) for name in prepared]


def _paths(folder: Path, videos: Path | None) -> list[Path]:
    if videos is None:
        return sorted(folder.glob("*.json"))
    names = [line.strip() for line in videos.read_text().splitlines()]
    return [folder / f"{name}.json" for name in names if name]


def _digest(paths: list[Path], noise: str) -> str:
    """A SHA-256 over every detection, to see that two runs had the same input."""
    sha = hashlib.sha256()
    for position, path in enumerate(paths):
        _, inputs = _prepare(path, noise, position)
        sha.update(path.stem.encode())
        for frame in inputs:
            for column in frame:
                sha.update(np.asarray(column, dtype=float).tobytes())
    return sha.hexdigest()


def _tracker(args: argparse.Namespace, settings: dict) -> dict:
    which = "program" if args.tree is None else "program of another tree"
    return {"which": which, "settings": settings, "fps": args.fps}


def _source(args: argparse.Namespace, paths: list[Path]) -> dict:
    """What the tracker got, with a digest that two runs on the same input share."""
    if args.detections is None:
        return {
            "source": "labels + noise",
            "profile": args.noise,
            "noise": PROFILES[args.noise]._asdict(),
            "input_sha256": _digest(paths, args.noise),
        }
    return {
        "source": "detection files",
        "meta": read_meta(args.detections),
        "input_sha256": digest(args.detections, [path.stem for path in paths]),
    }


def _report(
    args: argparse.Namespace, settings: dict, paths: list[Path], videos: list[dict]
) -> dict:
    listed = "".join(path.stem + "\n" for path in paths)
    return {
        "date": datetime.date.today().isoformat(),
        "commit": commit(),
        "command": " ".join(sys.argv),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "data": {
            "label_set": args.labels.resolve().parent.name,
            "split": args.labels.resolve().name,
            "videos": len(videos),
            "frames": sum(video["frames"] for video in videos),
            "list_sha256": hashlib.sha256(listed.encode()).hexdigest(),
        },
        "detections": _source(args, paths),
        "tracker": _tracker(args, settings),
        "scores": scores([video["counts"] for video in videos]),
        "errors": {v["name"]: v["error"] for v in videos if v["error"]},
        "videos": [{**v, "counts": _as_lists(v["counts"])} for v in videos],
    }


def _as_lists(counts: dict[str, Counts]) -> dict:
    return {
        group: {
            item.name: np.asarray(getattr(value, item.name)).tolist()
            for item in fields(Counts)
        }
        for group, value in counts.items()
    }


def _from_lists(counts: dict) -> dict[str, Counts]:
    return {
        group: Counts(
            **{
                name: np.array(value) if isinstance(value, list) else value
                for name, value in values.items()
            }
        )
        for group, values in counts.items()
    }


def _shown(key: str, value: float, sign: str = "") -> str:
    """Write a metric as its tables show it: a fraction in percent, a count as it is."""
    return f"{value if key in COUNTS else 100 * value:{sign}.1f}"


def _line(name: str, values: dict) -> str:
    return f"| {name} | " + " | ".join(_shown(k, values[k]) for k in METRICS) + " |"


def _header(first: str) -> str:
    columns = " | ".join((first, *METRICS))
    return f"| {columns} |\n|{'---|' * (len(METRICS) + 1)}"


def table(found: dict) -> str:
    """Return the scores of one run as a Markdown table, in percent but for IDSW."""
    rows = {"all boxes": found[ALL], "mean of the categories": found["mean"]}
    rows.update(found["classes"])
    lines = [_header("Boxes")]
    return "\n".join(lines + [_line(name, values) for name, values in rows.items()])


def _settings(args: argparse.Namespace) -> dict:
    """The settings of the measured tree, with those of `--settings` in their place."""
    settings = load_settings(ROOT if args.tree is None else args.tree.resolve())
    if args.settings is None:
        return settings
    changes = json.loads(args.settings.read_text())
    if "score_thr" in changes and args.detections is None:
        raise SystemExit("score_thr applies to --detections, not to --noise")
    settings.update(changes)
    if args.tree is None:  # another tree checks its own keys
        section = {k: v for k, v in settings.items() if k != "score_thr"}
        read_settings(section, str(args.settings))
    return settings


def run(args: argparse.Namespace) -> None:
    check_split(args.labels, args.official_val)
    settings = _settings(args)
    paths = _paths(args.labels, args.videos)
    if not paths:
        raise SystemExit(f"no label file in {args.labels}")
    if args.tree is None:
        work = partial(_measure, args=args, settings=settings)
        with ProcessPoolExecutor(args.jobs) as pool:
            videos = list(pool.map(work, enumerate(paths)))
    else:
        videos = _in_other_tree(paths, args, settings)
    report = _report(args, settings, paths, videos)
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(table(report["scores"]))
    if report["errors"]:
        print(f"The tracker stopped with an error in {len(report['errors'])} videos.")


def _interval(key: str, values: list[float]) -> str:
    difference, low, high = (_shown(key, value, "+") for value in values)
    return f"{difference} ({low} to {high})"


def compare(args: argparse.Namespace) -> None:
    first, second = (json.loads(path.read_text()) for path in args.reports)
    if first["detections"]["input_sha256"] != second["detections"]["input_sha256"]:
        raise SystemExit("the two runs did not get the same detections")
    videos = ([_from_lists(v["counts"]) for v in r["videos"]] for r in (first, second))
    found = paired_difference(*videos, repeats=args.repeats, seed=args.seed)
    print(_header("Second minus first"))
    for group, values in found.items():
        cells = " | ".join(_interval(k, values[k]) for k in METRICS)
        print(f"| {group} | {cells} |")


def _parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(required=True)
    one = commands.add_parser("run", help="measure one tracker")
    one.set_defaults(handler=run)
    one.add_argument("--labels", type=Path, required=True, help="folder of one split")
    one.add_argument("--videos", type=Path, help="list of video names; default: all")
    source = one.add_mutually_exclusive_group(required=True)
    source.add_argument("--detections", type=Path, help="folder of detect_videos")
    source.add_argument("--noise", choices=sorted(PROFILES))
    one.add_argument("--settings", type=Path, help="JSON file that replaces settings")
    one.add_argument("--out", type=Path, required=True, help="JSON file to write")
    one.add_argument("--fps", type=float, default=5.0, help="of the labelled frames")
    one.add_argument("--jobs", type=int, default=4, help="processes")
    one.add_argument("--official-val", action="store_true", help="allow a val folder")
    one.add_argument("--tree", type=Path, help="measure the tracker of this tree")
    one.add_argument("--python", help="the interpreter for --tree")
    two = commands.add_parser("compare", help="paired difference of two runs")
    two.set_defaults(handler=compare)
    two.add_argument("reports", type=Path, nargs=2, help="two JSON files of `run`")
    two.add_argument("--repeats", type=int, default=10_000)
    two.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.handler is run and (args.tree is None) != (args.python is None):
        parser.error("--tree and --python belong together")
    return args


def main(argv: list[str] | None = None) -> None:
    args = _parse(argv)
    args.handler(args)


if __name__ == "__main__":
    main()
