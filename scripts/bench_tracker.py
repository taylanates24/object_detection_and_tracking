"""Benchmark the tracker part of the pipeline on synthetic detections, on CPU.

The detector is replaced by a replay of pre-generated boxes, so the timings cover
the tracker only: matching, Kalman filtering, track bookkeeping and, optionally,
drawing. Of a tree whose `process_frame` takes a tracker, that function, the choice
of the tracks to show and `draw_tracks` are timed; of an older tree, `process_frame`.
The program is `motkit/program.py`, and in older trees `inference.py`.

Scenarios:
    A: the same 10 objects stay visible in every frame.
    B: 10 lanes where each object is replaced by a new one every 50 frames.

Usage:
    python scripts/bench_tracker.py generate --data detections.npz
    python scripts/bench_tracker.py run --data detections.npz --repo /path/to/tree
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import inspect
import itertools
import json
import os
import platform
import subprocess
import sys
import time
import types
from collections import deque
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

SEED = 0
FRAMES = 600
FPS = 30  # of the replayed frames, for a tracker that counts in seconds
LANES = 10
LIFETIME = 50
LANE_STAGGER = 5
ID_POOL = 30
BOX_HEIGHT = 50
BOX_WIDTH = 80
IMAGE_SHAPE = (720, 1280, 3)
SCENARIOS = ("A", "B")
FIELDS = ("boxes", "labels", "scores", "offsets")
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
CLASS_NAMES = (
    "pedestrian",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
    "traffic light",
    "traffic sign",
)
COLORS = [
    (255, 255, 0),
    (0, 255, 255),
    (241, 101, 72),
    (128, 128, 0),
    (128, 0, 128),
    (0, 0, 255),
    (128, 0, 128),
    (128, 0, 0),
    (128, 0, 128),
    (255, 0, 255),
]


def object_index(scenario: str, lane: int, frame: int) -> int:
    """Return which object occupies a lane in a frame (0 is the first one)."""
    if scenario == "A":
        return 0
    return (frame + LIFETIME - lane * LANE_STAGGER) // LIFETIME - (lane == 0)


def spawn_object(rng: np.random.RandomState, index: int) -> tuple[float, float]:
    """Return start x and speed; consecutive objects start far apart."""
    low, high = (50, 150) if index % 2 == 0 else (700, 800)
    return rng.uniform(low, high), rng.uniform(0.5, 1.5)


def make_box(rng: np.random.RandomState, lane: int, x: float) -> list[float]:
    """Return a jittered box as [y1, x1, y2, x2], the order the detector uses."""
    y = 10 + lane * 70
    box = np.array([y, x, y + BOX_HEIGHT, x + BOX_WIDTH], dtype=float)
    return list(box + rng.normal(0.0, 1.0, 4))


def generate_scenario(scenario: str) -> dict[str, np.ndarray]:
    """Generate the detections of one scenario as flat arrays plus frame offsets."""
    rng = np.random.RandomState(SEED)
    boxes, labels, scores, offsets = [], [], [], [0]
    current: dict[int, tuple[int, int, float, float]] = {}
    for frame in range(FRAMES):
        for lane in range(LANES):
            index = object_index(scenario, lane, frame)
            if lane not in current or current[lane][0] != index:
                current[lane] = (index, frame, *spawn_object(rng, index))
            _, born, start_x, speed = current[lane]
            boxes.append(make_box(rng, lane, start_x + speed * (frame - born)))
            labels.append(lane % len(CLASS_NAMES))
            scores.append(rng.uniform(0.5, 0.99))
        offsets.append(len(boxes))
    return {
        "boxes": np.array(boxes, dtype=np.float32),
        "labels": np.array(labels, dtype=np.int32),
        "scores": np.array(scores, dtype=np.float32),
        "offsets": np.array(offsets, dtype=np.int64),
    }


def count_objects(scenario: str, frames: int) -> int:
    """Count the distinct objects a scenario shows in its first `frames` frames."""
    return len(
        {
            (lane, object_index(scenario, lane, frame))
            for frame in range(frames)
            for lane in range(LANES)
        }
    )


def objects_before_first_death(max_age: int) -> int:
    """Count objects of scenario B seen before the first track returns its ID."""
    first_exit = next(
        frame
        for frame in range(1, FRAMES)
        if any(
            object_index("B", lane, frame) != object_index("B", lane, 0)
            for lane in range(LANES)
        )
    )
    return count_objects("B", min(first_exit + max_age + 1, FRAMES))


def digest(data: Any, scenario: str) -> str:
    """Return a SHA-256 over the array contents of one scenario."""
    sha = hashlib.sha256()
    for field in FIELDS:
        sha.update(data[f"{scenario}_{field}"].tobytes())
    return sha.hexdigest()


def generate(args: argparse.Namespace) -> None:
    """Write the detections of every scenario to one file, never overwriting."""
    if args.data.exists():
        raise SystemExit(f"{args.data} already exists, reuse it or remove it")
    arrays = {
        f"{scenario}_{field}": value
        for scenario in SCENARIOS
        for field, value in generate_scenario(scenario).items()
    }
    np.savez(args.data, **arrays)
    for scenario in SCENARIOS:
        print(scenario, digest(arrays, scenario))


def load_frames(path: Path, scenario: str) -> list[tuple]:
    """Return per-frame (boxes, labels, scores) in the detector's output format."""
    data = np.load(path)
    boxes, labels, scores, offsets = (data[f"{scenario}_{f}"] for f in FIELDS)
    spans = [slice(offsets[i], offsets[i + 1]) for i in range(len(offsets) - 1)]
    return [(list(boxes[span]), labels[span], scores[span]) for span in spans]


def beside(program: types.ModuleType, name: str) -> types.ModuleType:
    """Import a module of the tree that lies beside its program."""
    package = program.__package__  # "motkit", or "" for `inference.py`
    return importlib.import_module(f"{package}.{name}" if package else name)


class ReplayDetector:
    """Stand-in for the detector that returns pre-generated detections.

    Older trees call `detect_image`, later ones `detect`.
    """

    class_names = CLASS_NAMES

    def __init__(self, frames: list[tuple], pack: Any = None) -> None:
        self.frames = frames
        self.pack = pack  # `Detections` of the tree, if it has `detect`
        self.index = 0
        self.detector = types.SimpleNamespace(CLASSES=CLASS_NAMES)

    def detect_image(self, image: np.ndarray) -> tuple:
        """Return the detections of the current frame, ignoring the image."""
        return self.frames[self.index]

    def detect(self, image: np.ndarray) -> object:
        """The same detections, as a tree with the `detect` interface takes them."""
        boxes, labels, scores = self.frames[self.index]
        return self.pack(np.array(boxes).reshape(-1, 4), scores, labels)


def load_inference(repo: Path) -> types.ModuleType:
    """Import the program of a source tree, without its TensorRT detector."""
    stub = types.ModuleType("detector")
    stub.Detector = ReplayDetector
    sys.modules["detector"] = stub
    sys.path.insert(0, str(repo))
    program = repo / "motkit" / "program.py"
    if program.is_file():
        module = importlib.import_module("motkit.program")
    else:
        program = repo / "inference.py"
        module = importlib.import_module("inference")
    if Path(module.__file__).resolve() != program.resolve():
        raise SystemExit(f"imported {module.__file__}, expected {program}")
    return module


def tracker_settings(repo: Path) -> dict[str, Any]:
    """Read the tracker section of the tree's inference.yaml."""
    import yaml

    with open(repo / "inference.yaml") as handle:
        return yaml.safe_load(handle)["tracker"]


def keep_image(img: np.ndarray, *args: Any, **kwargs: Any) -> np.ndarray:
    """Replacement for `draw_boxes` that draws nothing."""
    return img


def id_argument(inference: types.ModuleType) -> dict[str, Any]:
    """Return the id argument of `process_frame`: `v0-legacy` uses a pool."""
    if "track_id_list" in inspect.signature(inference.process_frame).parameters:
        return {"track_id_list": deque(range(ID_POOL))}
    return {"track_ids": itertools.count()}


def takes_tracker(inference: types.ModuleType) -> bool:
    """Whether `process_frame` returns the tracks of a tracker that it is given."""
    return "tracker" in inspect.signature(inference.process_frame).parameters


def replay_tracks(
    inference: types.ModuleType, frames: list[tuple], cfg: dict
) -> dict[str, Any]:
    """Run a tree whose `process_frame` takes a tracker, and time each frame."""
    read_settings = getattr(inference, "read_settings", None)
    if read_settings is None:  # later trees keep it in `config.py`
        read_settings = beside(inference, "config").read_settings
    settings = read_settings(cfg, "inference.yaml")
    tracker = inference.Tracker(settings.tracker)
    detector = ReplayDetector(frames, beside(inference, "tracking").Detections)
    blank = np.zeros(IMAGE_SHAPE, dtype=np.uint8)
    durations = []
    seen: set[int] = set()
    for index in range(len(frames)):
        detector.index = index
        image = blank.copy()
        start = time.perf_counter_ns()
        found_by = detector if settings.detects_on(index) else None
        tracks = inference.process_frame(image, found_by, tracker, 1 / FPS)
        shown = tracks.visible(settings.keep_lost)
        inference.draw_tracks(image, shown, CLASS_NAMES, COLORS)
        durations.append(time.perf_counter_ns() - start)
        seen.update(tracks.ids.tolist())
    alive = len(tracks.ids)
    return {"ns": durations, "tracks_total": len(seen), "tracks_alive": alive}


def replay(inference: types.ModuleType, frames: list[tuple], cfg: dict) -> dict:
    """Run `process_frame` over all frames and time each call."""
    detector = ReplayDetector(frames)
    tracks: list = []
    ids = id_argument(inference)
    blank = np.zeros(IMAGE_SHAPE, dtype=np.uint8)
    durations = []
    seen: dict[int, Any] = {}  # holds the tracks, so no id() is used twice
    for index in range(len(frames)):
        detector.index = index
        image = blank.copy()
        start = time.perf_counter_ns()
        inference.process_frame(
            img=image,
            detector=detector,
            frame_count=index,
            max_age=cfg["max_age"],
            min_hits=cfg["min_hits"],
            tracker_list=tracks,
            colors=COLORS,
            num_skip_frame=cfg["skip_frame"],
            iou_thr=cfg["iou_thr"],
            **ids,
        )
        durations.append(time.perf_counter_ns() - start)
        seen.update((id(track), track) for track in tracks)
    alive = sum(t.no_losses <= cfg["max_age"] for t in tracks)
    return {"ns": durations, "tracks_total": len(seen), "tracks_alive": alive}


def worker(args: argparse.Namespace) -> None:
    """Measure one repeat in this process and print the result as JSON."""
    import cv2

    cv2.setNumThreads(1)
    repo = args.repo.resolve()
    inference = load_inference(repo)
    frames = load_frames(args.data, args.scenario)[: args.frames]
    run_frames = replay_tracks if takes_tracker(inference) else replay
    if not args.draw:  # the function that each kind of tree draws with
        name = "draw_tracks" if takes_tracker(inference) else "draw_boxes"
        setattr(inference, name, keep_image)
    result = run_frames(inference, frames, tracker_settings(repo))
    result["objects_total"] = count_objects(args.scenario, len(frames))
    print(json.dumps(result))


def spawn_worker(args: argparse.Namespace, scenario: str, draw: bool) -> dict:
    """Run one repeat in a fresh single-threaded interpreter."""
    command = [
        sys.executable,
        "-B",
        __file__,
        "worker",
        "--data",
        str(args.data),
        "--repo",
        str(args.repo),
        "--scenario",
        scenario,
        "--frames",
        str(args.frames),
    ]
    if draw:
        command.append("--draw")
    env = {**os.environ, **{name: "1" for name in THREAD_VARS}}
    result = subprocess.run(command, env=env, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(result.stderr)
    return json.loads(result.stdout.splitlines()[-1])


def summarize(runs: list[dict]) -> dict:
    """Aggregate repeats: median across repeats, plus the min-max spread."""
    ms = np.array([run["ns"] for run in runs]) / 1e6
    medians = np.median(ms, axis=1)
    fps = 1000.0 * ms.shape[1] / ms.sum(axis=1)
    window = min(100, ms.shape[1])
    values = {
        "median_ms": np.median(medians),
        "median_ms_min": medians.min(),
        "median_ms_max": medians.max(),
        "p95_ms": np.median(np.percentile(ms, 95, axis=1)),
        "fps": np.median(fps),
        "fps_min": fps.min(),
        "fps_max": fps.max(),
        "first100_median_ms": np.median(np.median(ms[:, :window], axis=1)),
        "last100_median_ms": np.median(np.median(ms[:, -window:], axis=1)),
    }
    summary = {key: round(float(value), 4) for key, value in values.items()}
    summary["objects_total"] = runs[0]["objects_total"]
    summary["tracks_total"] = runs[0]["tracks_total"]
    summary["tracks_alive"] = runs[0]["tracks_alive"]
    return summary


def package_version(distribution: str) -> str | None:
    """Return the installed version of a distribution, or None if it is missing."""
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def environment(args: argparse.Namespace) -> dict:
    """Describe what the numbers were measured with."""
    return {
        "python": platform.python_version(),
        "numpy": package_version("numpy"),
        "scipy": package_version("scipy"),
        "sklearn": package_version("scikit-learn"),
        "opencv": package_version("opencv-python-headless"),
        "cpu": args.cpu,
        "frames": args.frames,
        "repeats": args.repeats,
        "warmup": args.warmup,
    }


def run(args: argparse.Namespace) -> None:
    """Measure every scenario with drawing off and on."""
    os.sched_setaffinity(0, {args.cpu})
    args.repo = args.repo.resolve()
    packages = [args.repo / name for name in ("motkit", "tracking")]
    if not any(path.is_dir() for path in packages):  # `v0-legacy` has a pool of ids
        seen = objects_before_first_death(tracker_settings(args.repo)["max_age"])
        if seen >= ID_POOL:
            raise SystemExit(f"scenario B needs {seen} IDs before any is returned")
    data = np.load(args.data)
    report = {
        "environment": environment(args),
        "sha256": {s: digest(data, s) for s in SCENARIOS},
        "results": {},
    }
    for scenario in SCENARIOS:
        for draw in (False, True):
            for _ in range(args.warmup):
                spawn_worker(args, scenario, draw)
            runs = [spawn_worker(args, scenario, draw) for _ in range(args.repeats)]
            name = f"{scenario}_{'draw' if draw else 'no_draw'}"
            report["results"][name] = summarize(runs)
    print(json.dumps(report, indent=2))


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name, handler in (("generate", generate), ("run", run), ("worker", worker)):
        command = commands.add_parser(name)
        command.set_defaults(handler=handler)
        command.add_argument("--data", type=Path, required=True)
        if name == "generate":
            continue
        command.add_argument(
            "--repo", type=Path, default=Path(__file__).resolve().parents[1]
        )
        command.add_argument("--frames", type=int, default=FRAMES)
        if name == "run":
            command.add_argument("--repeats", type=int, default=10)
            command.add_argument("--warmup", type=int, default=1)
            command.add_argument("--cpu", type=int, default=0)
        else:
            command.add_argument("--scenario", choices=SCENARIOS, required=True)
            command.add_argument("--draw", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Dispatch to the chosen command."""
    args = parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
