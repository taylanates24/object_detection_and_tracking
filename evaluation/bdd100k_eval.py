"""Measure a tracker on BDD100K MOT labels, with detections made from the labels.

    python -m evaluation.bdd100k_eval run --labels DIR --noise normal --out A.json
    python -m evaluation.bdd100k_eval run --labels DIR --noise normal --new --out B.json
    python -m evaluation.bdd100k_eval compare A.json B.json

DIR holds one label file per video, and `--videos` can name a list of them, one name
per line. `run` measures the tracker of the program; `--new` that of
`tracking.Tracker`, and `--tree` with `--python` that of another source tree. The
detections are noisy labels, so the scores compare trackers with each other; they are
not the accuracy of the program on video. Outputs hold numbers derived from the
labels: keep them out of the repository.
"""

import argparse
import datetime
import hashlib
import json
import platform
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, fields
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
from evaluation.bootstrap import ALL, METRICS, paired_difference, scores
from evaluation.metrics import Counts
from evaluation.replay import replay
from evaluation.runner import KEEP_LOST, ROOT, follow, in_tree, load_settings
from tests.golden.harness import import_inference
from tracking import TrackerConfig

SEEDS = {"normal": 0, "hard": 1000}  # plus the position of the video in the list


def _prepare(path: Path, profile: str, position: int) -> tuple[list, list]:
    """Return the labels of a video and the detections made from them."""
    frames = read_video(path)
    found = noisy_detections(frames, PROFILES[profile], SEEDS[profile] + position)
    return frames, [tuple(detections) for detections in found]


def _track(inputs: list, args: argparse.Namespace, settings: dict) -> tuple:
    if args.new:
        return follow(inputs, args.fps, settings["skip_frame"])
    return replay(import_inference(), inputs, settings, args.fps)


def _measure(job: tuple, args: argparse.Namespace, settings: dict) -> dict:
    """Run one video in this process."""
    position, path = job
    frames, inputs = _prepare(path, args.noise, position)
    reported, error = _track(inputs, args, settings)
    return _video(path.stem, frames, reported, error)


def _video(name: str, frames: list, reported: list, error: str | None) -> dict:
    counts = video_counts(frames, reported)
    return {"name": name, "frames": len(frames), "error": error, "counts": counts}


def _in_other_tree(
    paths: list[Path], args: argparse.Namespace, settings: dict
) -> list[dict]:
    prepared = {p.stem: _prepare(p, args.noise, i) for i, p in enumerate(paths)}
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


def _commit() -> str:
    def git(*command: str) -> str:
        return subprocess.run(
            ["git", *command], cwd=ROOT, capture_output=True, text=True
        ).stdout.strip()

    head = git("rev-parse", "--verify", "--quiet", "HEAD") or "unknown"
    return head + ("+changes" if git("status", "--porcelain") else "")


def _tracker(args: argparse.Namespace, settings: dict) -> dict:
    if args.new:
        used = {**asdict(TrackerConfig()), "keep_lost": KEEP_LOST}
        return {"which": "tracking.Tracker", "settings": used, "fps": args.fps}
    which = "program" if args.tree is None else "program of another tree"
    return {"which": which, "settings": settings, "fps": args.fps}


def _report(
    args: argparse.Namespace, settings: dict, paths: list[Path], videos: list[dict]
) -> dict:
    listed = "".join(path.stem + "\n" for path in paths)
    return {
        "date": datetime.date.today().isoformat(),
        "commit": _commit(),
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
        "detections": {
            "source": "labels + noise",
            "profile": args.noise,
            "noise": PROFILES[args.noise]._asdict(),
            "input_sha256": _digest(paths, args.noise),
        },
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


def _line(name: str, values: dict) -> str:
    return f"| {name} | " + " | ".join(f"{100 * values[k]:.1f}" for k in METRICS) + " |"


def table(found: dict) -> str:
    """Return the scores of one run as a Markdown table, in percent."""
    rows = {"all boxes": found[ALL], "mean of the categories": found["mean"]}
    rows.update(found["classes"])
    lines = ["| Boxes | HOTA | IDF1 | MOTA |", "|---|---|---|---|"]
    return "\n".join(lines + [_line(name, values) for name, values in rows.items()])


def run(args: argparse.Namespace) -> None:
    check_split(args.labels, args.official_val)
    settings = load_settings(ROOT if args.tree is None else args.tree.resolve())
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


def _interval(values: list[float]) -> str:
    difference, low, high = (100 * value for value in values)
    return f"{difference:+.1f} ({low:+.1f} to {high:+.1f})"


def compare(args: argparse.Namespace) -> None:
    first, second = (json.loads(path.read_text()) for path in args.reports)
    if first["detections"]["input_sha256"] != second["detections"]["input_sha256"]:
        raise SystemExit("the two runs did not get the same detections")
    videos = ([_from_lists(v["counts"]) for v in r["videos"]] for r in (first, second))
    found = paired_difference(*videos, repeats=args.repeats, seed=args.seed)
    print("| Second minus first | HOTA | IDF1 | MOTA |\n|---|---|---|---|")
    for group, values in found.items():
        print(f"| {group} | {' | '.join(_interval(values[k]) for k in METRICS)} |")


def _parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(required=True)
    one = commands.add_parser("run", help="measure one tracker")
    one.set_defaults(handler=run)
    one.add_argument("--labels", type=Path, required=True, help="folder of one split")
    one.add_argument("--videos", type=Path, help="list of video names; default: all")
    one.add_argument("--noise", choices=sorted(PROFILES), required=True)
    one.add_argument("--out", type=Path, required=True, help="JSON file to write")
    one.add_argument("--fps", type=float, default=5.0, help="of the labelled frames")
    one.add_argument("--jobs", type=int, default=4, help="processes")
    one.add_argument("--official-val", action="store_true", help="allow a val folder")
    other = one.add_mutually_exclusive_group()
    other.add_argument("--new", action="store_true", help="measure tracking.Tracker")
    other.add_argument("--tree", type=Path, help="measure the tracker of this tree")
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
