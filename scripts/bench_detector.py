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

With `--model-only`, the model alone is timed. A picture is put on the GPU once; then
the engine is run on it again and again, and each run is timed from the moment it is
queued until the GPU is done, with no copy and nothing done on the CPU in between.
The non maximum suppression of a model that needs it is timed on its own, on the
outputs that the engine gives for `--nms-pictures` pictures, and a frame is a run
and a suppression.

In both, a process of nvidia-smi samples the clock of the GPU while frames are timed.

It does not start while the GPU is in use.
"""

import argparse
import json
import platform
import subprocess
import tempfile
import time
from collections.abc import Callable, Sequence
from functools import partial
from itertools import pairwise
from pathlib import Path
from typing import Any, NamedTuple, Protocol, Self

import cv2
import numpy as np

from motkit.detection.detector import Engine
from motkit.detection.model import ModelSpec, read_model
from motkit.detection.postprocess import Selection, postprocess
from motkit.detection.preprocess import Scale, preprocess

STAGES = ("decode", "preprocess", "inference", "postprocess")
MODEL_STAGES = ("submit", "wait", "engine", "nms", "total")  # of --model-only
Outputs = tuple[np.ndarray, np.ndarray, Scale]  # boxes, scores and scale of a picture
BUSY_MIB = 500  # GPU memory in use above this means that something else runs
CLOCK_FIELDS = {  # of nvidia-smi, under the names the numbers are written with
    "sm_mhz": "clocks.sm",
    "memory_mhz": "clocks.mem",
    "power_w": "power.draw",
    "temperature_c": "temperature.gpu",
    "throttle": "clocks_throttle_reasons.active",
    "pstate": "pstate",
}
CLOCK_COMMAND = [
    "nvidia-smi",
    "--id=0",
    "--format=csv,noheader,nounits",
    "--query-gpu=" + ",".join(CLOCK_FIELDS.values()),
    "--loop-ms=200",
]


class Plan(NamedTuple):
    """How often and at which threshold every engine is run."""

    warmup: int  # frames that are not timed
    rounds: int  # turns of each engine
    score_thr: float  # of the detections
    nms_pictures: int = 1000  # whose outputs the suppression alone is timed on


class Run(NamedTuple):
    """One thing that is measured."""

    name: str
    model: ModelSpec
    engine: str  # the file


class StagedEngine(Engine, Protocol):
    """An engine whose copies and run can be asked for one at a time."""

    def send(self, images: np.ndarray) -> None:
        """Put `images` into the input on the GPU."""

    def submit(self) -> None:
        """Queue one run."""

    def wait(self) -> None:
        """Wait until the GPU is done."""

    def read(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the outputs of the last run."""


def _clock_summary(rows: list[str]) -> dict[str, Any]:
    """Sum up the rows of nvidia-smi: the range of each number, and what else held."""
    values = [row.split(", ") for row in rows]
    summary: dict[str, Any] = {"samples": len(values), "rows": rows}
    if not values:
        return summary
    columns = dict(zip(CLOCK_FIELDS, zip(*values, strict=True), strict=True))
    for name, column in columns.items():
        if name in ("throttle", "pstate"):
            summary[name] = sorted(set(column))
            continue
        numbers = np.array(column, float)
        summary[name] = {
            "min": float(numbers.min()),
            "median": float(np.median(numbers)),
            "max": float(numbers.max()),
        }
    return summary


class ClockWatch:
    """Sample the clock of the GPU, in a process of its own, while a block runs.

    `summary` holds, after the block, what was sampled after `mark`.
    """

    def __enter__(self) -> Self:
        self.summary: dict[str, Any] = {}
        self._file = tempfile.NamedTemporaryFile("r")
        with open(self._file.name, "w") as output:
            self._process = subprocess.Popen(CLOCK_COMMAND, stdout=output)
        self._start = 0
        return self

    def _lines(self) -> list[str]:
        self._file.seek(0)
        return [line[:-1] for line in self._file if line.endswith("\n")]

    def rows(self) -> int:
        """The number of samples so far."""
        return len(self._lines())

    def mark(self) -> None:
        """Leave out of the summary what has been sampled until now."""
        self._start = self.rows()

    def __exit__(self, *_: object) -> None:
        self.summary = _clock_summary(self._lines()[self._start :])
        self._process.terminate()
        self._process.wait()
        self._file.close()


def image_paths(folder: Path, labels: Path | None) -> list[Path]:
    """Return the pictures: those of a COCO label file in its order, or of a folder."""
    if labels is None:
        return sorted(path for path in folder.iterdir() if path.is_file())
    images = json.loads(labels.read_text())["images"]
    return [folder / image["file_name"] for image in images]


def _decode(data: np.ndarray) -> np.ndarray:
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit("A picture cannot be decoded.")
    return image


def _frame(data: np.ndarray, run: Run, engine: Engine, score_thr: float) -> list[float]:
    """Run one frame; return the milliseconds of every stage."""
    stamps = [time.perf_counter()]
    image = _decode(data)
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
    run: Run,
    engine: Engine,
    pictures: list[np.ndarray],
    plan: Plan,
    clock: ClockWatch | None = None,
) -> tuple[np.ndarray, float]:
    """Measure one engine once.

    Args:
        run: The model of the engine.
        engine: Loaded.
        pictures: The encoded files; the first `plan.warmup` of them warm the engine
            up and the others are timed.
        plan: The warm-up and the threshold.
        clock: Marked after the warm-up.

    Returns:
        The milliseconds of every stage of every timed frame, (frames, stages), and
        the frames a second of a pass over the timed frames without stage timers.
    """
    for data in pictures[: plan.warmup]:
        _frame(data, run, engine, plan.score_thr)
    if clock:
        clock.mark()
    timed = pictures[plan.warmup :]
    times = np.array([_frame(data, run, engine, plan.score_thr) for data in timed])
    start = time.perf_counter()
    for data in timed:
        _frame(data, run, engine, plan.score_thr)
    return times, len(timed) / (time.perf_counter() - start)


def _percentiles(values: np.ndarray) -> dict[str, float]:
    return {
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
    }


def summarize(times: np.ndarray) -> dict[str, dict[str, float]]:
    """Return p50 and p95 of every stage and of the whole frame.

    Args:
        times: (frames, stages), milliseconds.
    """
    columns = dict(zip(STAGES, times.T, strict=True))
    columns["total"] = times.sum(axis=1)
    return {name: _percentiles(values) for name, values in columns.items()}


def program_turn(
    run: Run, engine: Engine, pictures: list[np.ndarray], plan: Plan
) -> dict[str, Any]:
    """One turn of an engine with the stages of the program."""
    with ClockWatch() as clock:
        times, rate = turn(run, engine, pictures, plan, clock)
    inference = times[:, STAGES.index("inference")]
    return {
        "stages": summarize(times),
        "frames_per_second": rate,
        "clock": clock.summary,
        "frames_ms": {"inference": inference.round(4).tolist()},
    }


def _run_times(
    engine: StagedEngine, frames: int, warmup: int, clock: ClockWatch
) -> np.ndarray:
    """Run the engine back to back on what its input holds.

    Returns:
        (frames, 2): the milliseconds until each run was queued, and then until the
        GPU was done with it.
    """
    for _ in range(warmup):
        engine.submit()
        engine.wait()
    stamps = np.empty((frames, 3))
    clock.mark()
    for row in stamps:
        row[0] = time.perf_counter()
        engine.submit()
        row[1] = time.perf_counter()
        engine.wait()
        row[2] = time.perf_counter()
    return 1000 * np.diff(stamps, axis=1)


def _outputs(run: Run, engine: Engine, pictures: list[np.ndarray]) -> list[Outputs]:
    """Return the boxes, the scores and the scale of every picture."""
    outputs = []
    for data in pictures:
        images, scale = preprocess(_decode(data), run.model)
        boxes, scores = engine(images)
        outputs.append((boxes[0], scores[0], scale))
    return outputs


def _nms_times(outputs: list[Outputs], frames: int, selection: Selection) -> np.ndarray:
    """Return the milliseconds that the outputs take to become detections."""
    for boxes, scores, scale in outputs[:100]:  # a warm-up that is not timed
        postprocess(boxes, scores, scale, selection)
    times = np.empty(frames)
    for index in range(frames):
        boxes, scores, scale = outputs[index % len(outputs)]
        start = time.perf_counter()
        postprocess(boxes, scores, scale, selection)
        times[index] = 1000 * (time.perf_counter() - start)
    return times


def summarize_model(run_ms: np.ndarray, nms_ms: np.ndarray | None) -> dict[str, Any]:
    """Sum up one turn of the model alone.

    Args:
        run_ms: (frames, 2), milliseconds to queue a run and to wait for it.
        nms_ms: (frames,), of the suppression; None for a model that has none.

    Returns:
        p50 and p95 of the parts, of the engine (both together) and of the frame (the
        engine and the suppression), and the frames a second that the mean times of
        the engine and of the frame give.
    """
    engine = run_ms.sum(axis=1)
    columns = {"submit": run_ms[:, 0], "wait": run_ms[:, 1], "engine": engine}
    if nms_ms is not None:
        columns["nms"] = nms_ms
    columns["total"] = engine if nms_ms is None else engine + nms_ms
    return {
        "stages": {name: _percentiles(values) for name, values in columns.items()},
        "engine_frames_per_second": float(1000 / engine.mean()),
        "frames_per_second": float(1000 / columns["total"].mean()),
    }


def model_turn(
    run: Run,
    engine: StagedEngine,
    pictures: list[np.ndarray],
    plan: Plan,
    outputs: dict[str, list[Outputs]],
) -> dict[str, Any]:
    """One turn of an engine without the copies.

    Args:
        run: The model of the engine.
        engine: Loaded.
        pictures: The encoded files; the first is put on the GPU and stays there.
        plan: The warm-up; all but `plan.warmup` of `len(pictures)` runs are timed.
        outputs: Of the engines by name, for the suppression; made in the first turn
            of a model that has one, after its runs are timed.
    """
    images, _ = preprocess(_decode(pictures[0]), run.model)
    frames = len(pictures) - plan.warmup
    with ClockWatch() as clock:
        engine.send(images)
        run_ms = _run_times(engine, frames, plan.warmup, clock)
    # the runs that were timed must have computed what a call computes
    for timed, called in zip(engine.read(), engine(images), strict=True):
        if not np.array_equal(timed, called, equal_nan=True):
            raise SystemExit(f"{run.name}: the runs do not give what a call gives.")
    nms_ms = None
    if run.model.nms_iou is not None:
        if run.name not in outputs:
            outputs[run.name] = _outputs(run, engine, pictures[: plan.nms_pictures])
        selection = Selection(plan.score_thr, run.model.nms_iou)
        nms_ms = _nms_times(outputs[run.name], frames, selection)
    parts = {"engine": run_ms.sum(axis=1), "nms": nms_ms}
    return {
        **summarize_model(run_ms, nms_ms),
        "clock": clock.summary,
        "frames_ms": {
            name: values.round(4).tolist()
            for name, values in parts.items()
            if values is not None
        },
    }


def combine(rounds: list[dict[str, Any]]) -> dict[str, Any]:
    """Join the rounds of one engine.

    Every value is the median of the rounds. `spreads` is how far the p50 of each
    stage moved between the rounds, as a part of its median; `spread` is that of the
    whole frame.
    """
    stages = {
        name: {
            key: float(np.median([one["stages"][name][key] for one in rounds]))
            for key in ("p50", "p95")
        }
        for name in rounds[0]["stages"]
    }
    spreads = {}
    for name in stages:
        p50s = [one["stages"][name]["p50"] for one in rounds]
        spreads[name] = float((max(p50s) - min(p50s)) / np.median(p50s))
    rates = {
        key: float(np.median([one[key] for one in rounds]))
        for key in rounds[0]
        if key.endswith("frames_per_second")
    }
    return {"stages": stages, **rates, "spread": spreads["total"], "spreads": spreads}


def _line(one: dict[str, Any]) -> str:
    """Say in one line what a turn measured."""
    parts = [
        f"{name} p50 {one['stages'][name]['p50']:.2f} ms, "
        f"p95 {one['stages'][name]['p95']:.2f} ms"
        for name in ("engine", "nms", "total")
        if name in one["stages"]
    ]
    parts.append(f"{one['frames_per_second']:.1f} frames a second")
    clock = one.get("clock", {})
    if "sm_mhz" in clock:
        sm = clock["sm_mhz"]
        parts.append(f"SM clock {sm['min']:.0f}-{sm['max']:.0f} MHz")
    return ", ".join(parts)


def measure(
    runs: list[Run],
    pictures: list[np.ndarray],
    plan: Plan,
    load: Callable[[str], Engine],
    take: Callable[..., dict[str, Any]] = program_turn,
) -> dict[str, Any]:
    """Measure the engines in turns; return every round and their median by name."""
    measured: dict[str, list[dict[str, Any]]] = {run.name: [] for run in runs}
    for number in range(1, plan.rounds + 1):
        for run in runs:
            one = take(run, load(run.engine), pictures, plan)
            measured[run.name].append(one)
            print(f"round {number} {run.name}: {_line(one)}", flush=True)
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


def _table(results: dict[str, Any], model_only: bool = False) -> str:
    """Lay the p50 and p95 of every engine out in columns, one stage in each.

    The last column is the spread of the whole frame between the rounds, or, for the
    model alone, of the engine.
    """
    names = MODEL_STAGES if model_only else (*STAGES, "total")
    judged = "engine" if model_only else "total"
    title = "p50 / p95, milliseconds a frame"
    header = "".join(f"{name:>16}" for name in names)
    lines = [title + (", the model alone" if model_only else "")]
    lines.append(f"{'':24}{header}    spread")
    for name, result in results.items():
        cells = [result["stages"].get(stage) for stage in names]
        times = [f"{c['p50']:.2f} / {c['p95']:.2f}" if c else "-" for c in cells]
        row = "".join(f"{text:>16}" for text in times)
        lines.append(f"{name:24}{row}{100 * result['spreads'][judged]:9.1f}%")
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
    parser.add_argument(
        "--model-only",
        action="store_true",
        help="time the engine without the copies, and the suppression on its own",
    )
    parser.add_argument(
        "--nms-pictures",
        type=int,
        default=1000,
        help="of --model-only: pictures whose outputs are suppressed",
    )
    options = parser.parse_args(arguments)
    if min(options.frames, options.rounds, options.nms_pictures) < 1:
        parser.error("--frames, --rounds and --nms-pictures need 1 or more")
    if options.warmup < 0:
        parser.error("--warmup needs 0 or more")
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

    from motkit.detection.trt_engine import TrtEngine

    plan = Plan(options.warmup, options.rounds, options.score_thr, options.nms_pictures)
    take = partial(model_turn, outputs={}) if options.model_only else program_turn
    results = measure(runs, pictures, plan, TrtEngine, take)
    print(_table(results, options.model_only))
    for name, result in results.items():
        alone = result.get("engine_frames_per_second")
        engine = f"{alone:.1f} by the engine alone, " if alone else ""
        print(f"{name}: {engine}{result['frames_per_second']:.1f} frames a second")
    if options.output:
        report = {
            "tensorrt": tensorrt.__version__,
            "python": platform.python_version(),
            "gpu": {"before": before, "after": gpu_state()},
            "pictures": len(set(paths[:count])),
            "warmup": options.warmup,
            "frames": options.frames,
            "score_thr": options.score_thr,
            "model_only": options.model_only,
            "nms_pictures": options.nms_pictures,
            "results": results,
        }
        options.output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
