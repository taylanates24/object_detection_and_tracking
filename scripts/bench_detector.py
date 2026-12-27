"""Measure the speed of TensorRT engines on pictures, on an NVIDIA GPU.

python -m scripts.bench_detector --run models/yolox_x.yaml fp32.engine \
    --run models/yolox_x.yaml fp16.engine --images folder --output result.json

A frame goes through the stages of the program one at a time: decode the JPEG,
prepare the image, run the engine (with the copies to and from the GPU) and turn the
outputs into detections. The files are read into memory first, so the disk is not
timed. The engines take turns, A, B, A, B, for `--rounds` rounds, so that a change of
the machine during the measurement reaches all of them; each turn loads the engine,
runs `--warmup` frames that are not timed and then `--frames` timed ones. The frames a
second come from a pass of their own, without a timer around each stage.

It does not start while the GPU is in use.
"""

import argparse
import json
import platform
import subprocess
import time
from collections.abc import Callable, Sequence
from itertools import pairwise
from pathlib import Path
from typing import Any, NamedTuple

import cv2
import numpy as np

from detection.detector import Engine
from detection.model import ModelSpec, read_model
from detection.postprocess import Selection, postprocess
from detection.preprocess import preprocess

STAGES = ("decode", "preprocess", "inference", "postprocess")
BUSY_MIB = 500  # GPU memory in use above this means that something else runs


class Plan(NamedTuple):
    """How often and at which threshold every engine is run."""

    warmup: int  # frames that are not timed
    rounds: int  # turns of each engine
    score_thr: float  # of the detections


class Run(NamedTuple):
    """One thing that is measured."""

    name: str
    model: ModelSpec
    engine: str  # the file


def image_paths(folder: Path, labels: Path | None) -> list[Path]:
    """Return the pictures: those of a COCO label file in its order, or of a folder."""
    if labels is None:
        return sorted(path for path in folder.iterdir() if path.is_file())
    images = json.loads(labels.read_text())["images"]
    return [folder / image["file_name"] for image in images]


def _frame(data: np.ndarray, run: Run, engine: Engine, score_thr: float) -> list[float]:
    """Run one frame; return the milliseconds of every stage."""
    stamps = [time.perf_counter()]
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit("A picture cannot be decoded.")
    stamps.append(time.perf_counter())
    images, scale = preprocess(image, run.model)
    stamps.append(time.perf_counter())
    boxes, scores = engine(images)
    stamps.append(time.perf_counter())
    selection = Selection(score_thr, run.model.nms_iou)
    postprocess(boxes[0], scores[0], scale, selection)
    stamps.append(time.perf_counter())
    return [1000 * (end - start) for start, end in pairwise(stamps)]


def turn(
    run: Run, engine: Engine, pictures: list[np.ndarray], plan: Plan
) -> tuple[np.ndarray, float]:
    """Measure one engine once.

    Args:
        run: The model of the engine.
        engine: Loaded.
        pictures: The encoded files; the first `plan.warmup` of them warm the engine
            up and the others are timed.
        plan: The warm-up and the threshold.

    Returns:
        The milliseconds of every stage of every timed frame, (frames, stages), and
        the frames a second of a pass over the timed frames without stage timers.
    """
    for data in pictures[: plan.warmup]:
        _frame(data, run, engine, plan.score_thr)
    timed = pictures[plan.warmup :]
    times = np.array([_frame(data, run, engine, plan.score_thr) for data in timed])
    start = time.perf_counter()
    for data in timed:
        _frame(data, run, engine, plan.score_thr)
    return times, len(timed) / (time.perf_counter() - start)


def summarize(times: np.ndarray) -> dict[str, dict[str, float]]:
    """Return p50 and p95 of every stage and of the whole frame.

    Args:
        times: (frames, stages), milliseconds.
    """
    columns = dict(zip(STAGES, times.T, strict=True))
    columns["total"] = times.sum(axis=1)
    return {
        name: {
            "p50": float(np.percentile(values, 50)),
            "p95": float(np.percentile(values, 95)),
        }
        for name, values in columns.items()
    }


def combine(rounds: list[dict[str, Any]]) -> dict[str, Any]:
    """Join the rounds of one engine.

    Every value is the median of the rounds. `spread` is how far the p50 of the whole
    frame moved between the rounds, as a part of its median.
    """
    stages = {
        name: {
            key: float(np.median([one["stages"][name][key] for one in rounds]))
            for key in ("p50", "p95")
        }
        for name in rounds[0]["stages"]
    }
    totals = [one["stages"]["total"]["p50"] for one in rounds]
    return {
        "stages": stages,
        "frames_per_second": float(
            np.median([one["frames_per_second"] for one in rounds])
        ),
        "spread": float((max(totals) - min(totals)) / np.median(totals)),
    }


def measure(
    runs: list[Run],
    pictures: list[np.ndarray],
    plan: Plan,
    load: Callable[[str], Engine],
) -> dict[str, Any]:
    """Measure the engines in turns; return every round and their median by name."""
    measured: dict[str, list[dict[str, Any]]] = {run.name: [] for run in runs}
    for number in range(1, plan.rounds + 1):
        for run in runs:
            times, rate = turn(run, load(run.engine), pictures, plan)
            one: dict[str, Any] = {
                "stages": summarize(times),
                "frames_per_second": rate,
            }
            measured[run.name].append(one)
            total = one["stages"]["total"]
            print(
                f"round {number} {run.name}: p50 {total['p50']:.2f} ms, "
                f"p95 {total['p95']:.2f} ms, {rate:.1f} frames a second",
                flush=True,
            )
    return {name: {**combine(ran), "rounds": ran} for name, ran in measured.items()}


def gpu_state() -> dict[str, str]:
    """Return what nvidia-smi says about the first GPU."""
    keys = ("name", "driver_version", "memory.used", "temperature.gpu", "clocks.sm")
    command = ["nvidia-smi", "--id=0", "--format=csv,noheader,nounits"]
    command.append("--query-gpu=" + ",".join(keys))
    output = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    return dict(zip(keys, output.strip().split(", "), strict=True))


def check_free(state: dict[str, str]) -> None:
    """Stop if something else uses the GPU."""
    used = int(state["memory.used"])
    if used > BUSY_MIB:
        raise SystemExit(
            f"The GPU is in use: {used} MiB of its memory are taken. Stop the other "
            "programs, then measure."
        )


def _table(results: dict[str, Any]) -> str:
    """Lay the p50 and p95 of every engine out in columns, one stage in each."""
    names = (*STAGES, "total")
    header = "".join(f"{name:>16}" for name in names)
    lines = ["p50 / p95, milliseconds a frame", f"{'':24}{header}    spread"]
    for name, result in results.items():
        cells = [result["stages"][stage] for stage in names]
        times = [f"{cell['p50']:.2f} / {cell['p95']:.2f}" for cell in cells]
        row = "".join(f"{text:>16}" for text in times)
        lines.append(f"{name:24}{row}{100 * result['spread']:9.1f}%")
    return "\n".join(lines)


def _arguments(arguments: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--run",
        nargs=2,
        action="append",
        required=True,
        metavar=("MODEL", "ENGINE"),
        help="the definition file of a model and an engine of it; may be repeated",
    )
    parser.add_argument("--images", type=Path, required=True, help="their folder")
    parser.add_argument(
        "--labels", type=Path, help="a COCO file that lists the pictures in order"
    )
    parser.add_argument("--warmup", type=int, default=200, help="frames not timed")
    parser.add_argument("--frames", type=int, default=1000, help="frames timed")
    parser.add_argument("--rounds", type=int, default=5, help="turns of each engine")
    parser.add_argument(
        "--score-thr", type=float, default=0.4, help="least score of a detection"
    )
    parser.add_argument("--output", type=Path, help="write the numbers to this JSON")
    options = parser.parse_args(arguments)
    if min(options.frames, options.rounds) < 1 or options.warmup < 0:
        parser.error("--frames and --rounds need 1 or more, --warmup 0 or more")
    return options


def main(arguments: Sequence[str] | None = None) -> None:
    """Run the measurement with the arguments of the command line."""
    options = _arguments(arguments)
    runs = [
        Run(Path(engine).stem, read_model(model), engine)
        for model, engine in options.run
    ]
    if len({run.name for run in runs}) != len(runs):
        raise SystemExit("The engine files need different names.")
    paths = image_paths(options.images, options.labels)
    if not paths:
        raise SystemExit(f"{options.images}: there is no picture.")
    count = options.warmup + options.frames  # fewer pictures are used again
    pictures = [np.fromfile(path, np.uint8) for path in paths[:count]]
    pictures = [pictures[index % len(pictures)] for index in range(count)]
    before = gpu_state()
    check_free(before)

    import tensorrt  # needs a GPU, as the engine below

    from detection.trt_engine import TrtEngine

    plan = Plan(options.warmup, options.rounds, options.score_thr)
    results = measure(runs, pictures, plan, TrtEngine)
    print(_table(results))
    for name, result in results.items():
        print(f"{name}: {result['frames_per_second']:.1f} frames a second")
    if options.output:
        report = {
            "tensorrt": tensorrt.__version__,
            "python": platform.python_version(),
            "gpu": {"before": before, "after": gpu_state()},
            "pictures": len(set(paths[:count])),
            "warmup": options.warmup,
            "frames": options.frames,
            "score_thr": options.score_thr,
            "results": results,
        }
        options.output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
