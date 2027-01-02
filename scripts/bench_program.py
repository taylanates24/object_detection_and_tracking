"""Measure where the time of the program goes, on a video, on an NVIDIA GPU.

python -m scripts.bench_program --run models/dfine_s.yaml dfine_s_fp16.engine \
    --video video.mp4 --rounds 5 --output result.json

What is timed is `inference.py` itself. Each turn runs it in a process of its own, in
which the functions it calls are replaced by ones that note when they started and
ended, so no file of the program changes. The stages of a frame are decoding, preparing,
submitting the work of the engine, waiting for its outputs, turning them into
detections, tracking, drawing and encoding. CUDA events on the stream of the
engine split its work into the copy to the GPU, the model and the copy back, without a
wait that the program does not make. "detect" is the time that the program spends on
the detections of a frame: preparing, submitting, waiting and the outputs into
detections.

For a model whose input the program makes on the GPU (`motkit.detection.cuda_detector`),
preparing is what the host does for it: it copies the picture into pinned memory and
queues the copy to the GPU and the kernel. The events then split the work of the stream
into the copy, the kernel, the model and the copy back. With `--compare-cpu` every case
also takes turns with the input made on the CPU.

The detector runs pictures of one size from a CUDA graph. The host then only copies
the picture into pinned memory while preparing, submitting is the launch of the graph,
and the events give the time of the whole graph, not of its parts. With
`--compare-no-graph` every case also takes turns without graphs. A turn whose frames
after the warm-up are not all run as its case says stops the measurement.

`--cpp PROGRAM` gives every case also to the C++ program, in turns with the Python
one. It notes its own stages, under the same names and on the same clock
(`cpp/src/stamps.h`), so one analysis sums up both. It does not split the work of the
GPU, so no CUDA events are queued for either of them then.

With `--real-time` the frames are taken at the rate of the video, as a live source
gives them, and every frame is finished before the detector starts on the next one.
The latency of a frame then counts from the moment at which it is due, plus the time
of its decoding; "pace" is the time that the program waits for a frame to be due.

Decoding and encoding run in threads of their own, and their times are noted there.
"read" is the time that the program waits for the next frame, and "write" the time in
which it hands one over to be encoded. A time that no stage explains is one of the
program: neither of the two other threads counts for it.

The program lets the GPU work on a frame while it tracks, draws and writes the one
before. The stages of a frame are then noted as they ran, with those of other frames
in between. With `--compare-no-overlap` every case also takes turns in which each frame
is finished before the next one is read; this too is checked in the frames after the
warm-up.

Latency is the time from the start of the decoding of a frame to the end of its last
stage; "queued" is the part of it in which no stage of the frame ran, and "to_tracks" is
the time from the frame in memory to its tracks. Throughput is the number of frames
after the warm-up divided by the time between the ends of the frames. The part of that
time in which no stage of any frame ran is reported as unexplained. While a turn runs,
its memory, CPU and GPU use are sampled from outside (`scripts.usage`).

The cases are every engine with every video, with and without writing the output, and
they take turns for `--rounds` rounds. A turn waits until the GPU and the CPUs are free;
one during which something else used them is marked and run again. With `--cost`, the
program as it is runs beside the measured one, to tell what the measurement costs and
whether both write the same video.
"""

import argparse
import functools
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, suppress
from functools import partial
from itertools import pairwise
from pathlib import Path
from typing import Any, NamedTuple, Protocol, cast

import cv2
import numpy as np
import yaml

from motkit import program
from motkit.detection import detector as detector_module
from motkit.drawing import draw_tracks
from motkit.tracking import Tracker
from motkit.video import Frame, Output, Video, open_output, open_video
from scripts import usage
from scripts.bench_detector import BUSY_MIB, gpu_state

ROOT = Path(__file__).resolve().parents[1]
# of a frame, in the order they run; the first and the last in threads of their own
STAGES = (
    "decode",
    "preprocess",
    "submit",
    "wait",
    "postprocess",
    "tracker",
    "drawing",
    "encode",
)
# those that a run of a batch of frames notes once
PER_RUN = ("preprocess", "submit", "wait")
# in which the program waits for the other threads, or hands a frame to them
HANDOVERS = ("read", "write")
# The work of a frame on the stream, by CUDA events, by the number of its parts: from a
# CUDA graph, with the input made on the CPU, and with it made on the GPU
SPLITS = {
    1: ("graph",),
    3: ("copy_to_gpu", "model", "copy_from_gpu"),
    4: ("copy_to_gpu", "kernel", "model", "copy_from_gpu"),
}
VARIANTS = ("program", "timers", "events", "sampled")  # of --cost
CPP_VARIANTS = ("program", "timers", "sampled")  # it queues no events
PROGRAM_LINE = re.compile(r"frames: (\d+); ([\d.]+) frames a second")
POWERSHELL = Path("/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe")
# one reading is noisy, and the first ones still see PowerShell start: wait, then take
# the median of five
HOST_CPU = (
    "Start-Sleep 2; $s = 1..5 | ForEach-Object { Start-Sleep -Milliseconds 700; "
    "(Get-CimInstance Win32_PerfFormattedData_PerfOS_Processor "
    "-Filter \"Name='_Total'\").PercentProcessorTime }; ($s | Sort-Object)[2]"
)
RERUNS = 2  # of a turn during which something else ran


class Marks(Protocol):
    """Points in the queue of the GPU around the parts of the work of a frame."""

    paused: bool  # no point is queued

    def record(self, stream: Any) -> None:
        """Queue the next point."""

    def split(self) -> list[float]:
        """Return the milliseconds between the points queued since the last split.

        The GPU must be done with them.
        """


class NoMarks:
    """`Marks` of a turn without events: nothing is queued."""

    paused = False

    def record(self, stream: Any) -> None:
        pass

    def split(self) -> list[float]:
        return []


class CudaMarks:
    """`Marks` made of CUDA events."""

    def __init__(self) -> None:
        from cuda.bindings import runtime as cuda  # needs a GPU

        from motkit.detection.cuda_status import checked

        self._cuda, self._checked = cuda, checked
        self._events = [checked(cuda.cudaEventCreate()) for _ in range(5)]
        self._queued = 0
        self.paused = False

    def record(self, stream: Any) -> None:
        if self.paused:
            return
        event = self._events[self._queued]
        self._checked(self._cuda.cudaEventRecord(event, stream))
        self._queued += 1

    def split(self) -> list[float]:
        points, self._queued = self._events[: self._queued], 0
        elapsed = self._cuda.cudaEventElapsedTime
        return [self._checked(elapsed(a, b)) for a, b in pairwise(points)]


class Recorder:
    """Notes when every stage started and ended; the nth time is of the nth frame."""

    def __init__(self) -> None:
        self.stamps: defaultdict[str, list[tuple[float, float]]] = defaultdict(list)
        self.split: list[list[float]] = []  # of every run of the engine, SPLITS
        self.tracks: list[int] = []  # shown in every frame
        self.graphed: list[bool] = []  # of `CudaDetector`: whether from a graph

    def add(self, stage: str, start: float) -> None:
        """Note a stage that started at `start` and ends now."""
        self.stamps[stage].append((start, time.perf_counter()))

    def waited(self, start: float, marks: Marks) -> None:
        """Note a wait for the engine that started at `start`, and what it ran."""
        self.add("wait", start)
        if split := marks.split():
            self.split.append(split)

    def timed(self, stage: str, function: Callable[..., Any]) -> Callable[..., Any]:
        """Return `function`, noting every call of it as `stage`."""

        def call(*arguments: Any) -> Any:
            start = time.perf_counter()
            result = function(*arguments)
            self.add(stage, start)
            return result

        return call


def timed_engine(
    base: type, recorder: Recorder, make_marks: Callable[[], Marks] | None
) -> type:
    """Return `base`, an engine like `TrtEngine`, that notes the time of its calls.

    A call is `submit` until it waits for the GPU, and `wait` from there on. With
    `make_marks`, the queue of the GPU is marked around the copy of the input, the
    run of the model and the copies of the outputs.
    """

    class Timed(base):  # type: ignore[misc]
        def __init__(self, *arguments: Any) -> None:
            super().__init__(*arguments)
            self._marks = (make_marks or NoMarks)()
            self._called: float | None = None  # when, inside a call only
            self._waits = 0.0

        def __call__(self, images: np.ndarray) -> Any:
            self._called = time.perf_counter()
            outputs = super().__call__(images)
            recorder.waited(self._waits, self._marks)
            return outputs

        def _mark(self) -> None:
            self._marks.record(self._stream)

        def _copy_in(self, images: np.ndarray) -> None:
            self._mark()
            super()._copy_in(images)
            self._mark()

        def submit(self) -> None:
            super().submit()
            self._mark()

        def copy_out(self) -> None:
            super().copy_out()
            self._mark()

        def wait(self) -> None:
            if self._called is not None:
                recorder.add("submit", self._called)
                self._called, self._waits = None, time.perf_counter()
            super().wait()

    return Timed


def timed_preprocessor(base: type, make_marks: Callable[[], Marks] | None) -> type:
    """Return `base`, like `CudaPreprocessor`, that marks the queue of the GPU.

    The marks are around the copy of the picture and after the kernel; they are those
    of the engine, so `make_marks` has to give the same ones every time.
    """

    class Timed(base):  # type: ignore[misc]
        def __init__(self, model: Any, stream: int, destination: int) -> None:
            super().__init__(model, stream, destination)
            self._marked = stream
            self._marks = (make_marks or NoMarks)()

        def _mark(self) -> None:
            self._marks.record(self._marked)

        def _send(self, size: Any) -> None:
            self._mark()
            super()._send(size)
            self._mark()

        def _launch(self, size: Any) -> None:
            super()._launch(size)
            self._mark()

    return Timed


def timed_detector(
    base: type,
    recorder: Recorder,
    make_marks: Callable[[], Marks] | None,
    graph: bool,
) -> type:
    """Return `base`, like `CudaDetector`, that notes the time of its steps.

    They are `preprocess`, `submit` and `wait`, with and without a graph; with `graph`
    False it has none. A graph is marked at its ends only, and nothing is marked while
    one is captured.
    """

    class Timed(base):  # type: ignore[misc]
        def __init__(self, *arguments: Any) -> None:
            super().__init__(*arguments, graph=graph)
            self._marks = (make_marks or NoMarks)()

        def _prepare(self, image: np.ndarray) -> Any:
            start = time.perf_counter()
            scale = super()._prepare(image)
            recorder.add("preprocess", start)
            return scale

        def _submit(self) -> None:
            start = time.perf_counter()
            if self.on_graph:  # the engine marks its own work without one
                self._marks.record(self._gpu_engine.stream)
            super()._submit()
            if self.on_graph:
                self._marks.record(self._gpu_engine.stream)
            recorder.add("submit", start)
            recorder.graphed.append(self.on_graph)

        def _collect(self, scale: Any) -> Any:
            start = time.perf_counter()
            outputs = super()._collect(scale)
            recorder.waited(start, self._marks)
            return outputs

        def _capture(self) -> Any:
            self._marks.paused = True  # an event recorded now would be in the graph
            try:
                return super()._capture()
            finally:
                self._marks.paused = False

    return Timed


class _TimedCapture:
    """A capture of OpenCV whose reads that give a frame are noted as "decode"."""

    def __init__(self, capture: Any, recorder: Recorder) -> None:
        self._capture, self._recorder = capture, recorder

    def __getattr__(self, name: str) -> Any:
        return getattr(self._capture, name)

    def read(self) -> tuple[bool, Any]:
        start = time.perf_counter()
        found, frame = self._capture.read()
        if found:
            self._recorder.add("decode", start)
        return found, frame


class _TimedWriter:
    """A writer of OpenCV whose writes are noted as "encode"."""

    fourcc = staticmethod(cv2.VideoWriter.fourcc)

    def __init__(self, writer: Any, recorder: Recorder) -> None:
        self._writer = writer
        self.write = recorder.timed("encode", writer.write)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._writer, name)


@contextmanager
def _replaced(changes: list[tuple[Any, str, Any]]) -> Iterator[None]:
    """Set the attributes for the length of the block."""
    before = [(owner, name, getattr(owner, name)) for owner, name, _ in changes]
    try:
        for owner, name, value in changes:
            setattr(owner, name, value)
        yield
    finally:
        for owner, name, value in before:
            setattr(owner, name, value)


def wait_until_due(recorder: Recorder, first: float, after: float) -> None:
    """Wait for the moment at which a live source gives a frame, and note both.

    Args:
        recorder: Gets the moment as "due" and the waiting as "pace".
        first: When the first frame was there.
        after: Seconds from then to this frame in the video.
    """
    now, due = time.perf_counter(), first + after
    time.sleep(max(0.0, due - now))
    recorder.add("pace", now)
    recorder.stamps["due"].append((due, due))


def frames_timer(
    recorder: Recorder, real_time: bool
) -> Callable[[Video], Iterator[Frame]]:
    """Return `Video.frames` noting the wait for every frame as "read".

    With `real_time` it gives no frame before it is due.
    """
    read = Video.frames

    def timed_frames(video: Video) -> Iterator[Frame]:
        frames = read(video)
        first = None
        while True:
            start = time.perf_counter()
            try:
                frame = next(frames)
            except StopIteration:
                return
            recorder.add("read", start)
            if real_time:
                first = time.perf_counter() if first is None else first
                wait_until_due(recorder, first, frame.number / video.fps)
            yield frame

    return timed_frames


@contextmanager
def instrumented(recorder: Recorder, real_time: bool = False) -> Iterator[None]:
    """Note the stages of every run of the program inside the block.

    With `real_time` every frame is held back until it is due. The engine is not
    wrapped here: see `timed_engine`.
    """
    load = program.load_detector
    opened_writer = cv2.VideoWriter

    class Writer(_TimedWriter):
        def __init__(self, *target: Any) -> None:
            super().__init__(opened_writer(*target), recorder)

    @contextmanager
    def timed_video(path: str) -> Iterator[Any]:
        with open_video(path) as video:
            capture = _TimedCapture(video.capture, recorder)
            yield video._replace(capture=cast(cv2.VideoCapture, capture))

    @contextmanager
    def timed_output(path: str | None, video: Any) -> Iterator[Any]:
        with open_output(path, video) as output:
            yield output
            start = time.perf_counter()
        recorder.add("close", start)  # the file is completed on leaving the block

    def timed_draw(image: np.ndarray, tracks: Any, *rest: Any) -> None:
        start = time.perf_counter()
        draw_tracks(image, tracks, *rest)
        recorder.add("drawing", start)
        recorder.tracks.append(len(tracks.ids))

    class TimedTracker(Tracker):
        update = recorder.timed("tracker", Tracker.update)

    changes = [
        (program, "open_video", timed_video),
        (cv2, "VideoWriter", Writer),
        (Video, "frames", frames_timer(recorder, real_time)),
        (Output, "write", recorder.timed("write", Output.write)),
        (program, "open_output", timed_output),
        (program, "draw_tracks", timed_draw),
        (program, "load_detector", recorder.timed("load", load)),
        (program, "Tracker", TimedTracker),
    ]
    for name in ("preprocess", "postprocess"):
        function = recorder.timed(name, getattr(detector_module, name))
        changes.append((detector_module, name, function))
    with _replaced(changes):
        yield


def run_program(
    config: str, recorder: Recorder, real_time: bool = False
) -> dict[str, Any]:
    """Run the program on a config file and return what was noted."""
    with instrumented(recorder, real_time):
        start = time.perf_counter()
        program.main(["--infer_cfg", config])
        end = time.perf_counter()
    return {
        "run": [start, end],
        "stamps": recorder.stamps,
        "split": recorder.split,
        "tracks": recorder.tracks,
        "graphed": recorder.graphed,
    }


def child(arguments: Sequence[str]) -> None:
    """Run one measured turn: `--child CONFIG RECORD`, and the flags of the turn."""
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("record", type=Path)
    parser.add_argument("--no-events", action="store_true")
    parser.add_argument("--cpu-preprocess", action="store_true")
    parser.add_argument("--no-graph", action="store_true")
    parser.add_argument("--no-overlap", action="store_true")
    parser.add_argument("--real-time", action="store_true")
    options = parser.parse_args(arguments)
    recorder = Recorder()
    start = time.perf_counter()
    from motkit.detection import cuda_detector, cuda_preprocess, resample, trt_engine

    imported = time.perf_counter() - start
    make_marks = None if options.no_events else functools.cache(CudaMarks)
    engine = timed_engine(trt_engine.TrtEngine, recorder, make_marks)
    trt_engine.TrtEngine = engine  # type: ignore[assignment, misc]
    preprocessor = timed_preprocessor(cuda_preprocess.CudaPreprocessor, make_marks)
    cuda_preprocess.CudaPreprocessor = preprocessor  # type: ignore[assignment, misc]
    detector = timed_detector(
        cuda_detector.CudaDetector, recorder, make_marks, not options.no_graph
    )
    cuda_detector.CudaDetector = detector  # type: ignore[assignment, misc]
    if options.cpu_preprocess:  # the program chooses the CPU then
        resample.runs_on_gpu = lambda model: False
    if options.no_overlap:  # a frame is then asked for as soon as it is started
        program.look_ahead = iter  # type: ignore[assignment]
    record = run_program(options.config, recorder, options.real_time)
    options.record.write_text(json.dumps({**record, "import_s": imported}))


def _percentiles(values: np.ndarray) -> dict[str, float]:
    return {
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
    }


def levels(values: np.ndarray) -> list[dict[str, float]] | None:
    """Tell apart the levels of a stage whose frames fall around a few values.

    A level is a peak of the histogram of the times: 0.5 ms or more from every higher
    peak, with a dip to under half of its height between them, and 2 % of the frames
    or more around it.

    Returns:
        The share of the frames and their p50 for every level, the fastest first; each
        frame belongs to the nearest one. None if there is only one level.
    """
    edges = np.arange(values.min(), values.max() + 0.2, 0.1)
    heights = np.convolve(np.histogram(values, edges)[0], [1, 1, 1], "same")
    peaks: list[int] = []
    for index in np.argsort(-heights, kind="stable"):
        if heights[index] < 0.02 * values.size:
            break
        if all(
            abs(index - other) >= 5
            and heights[min(index, other) : max(index, other)].min()
            < heights[index] / 2
            for other in peaks
        ):
            peaks.append(int(index))
    if len(peaks) < 2:
        return None
    centres = edges[sorted(peaks)] + 0.05
    nearest = np.abs(values[:, None] - centres).argmin(axis=1)
    return [
        {
            "share": float(np.mean(nearest == level)),
            "p50": float(np.median(values[nearest == level])),
        }
        for level in range(len(centres))
    ]


def per_frame(record: dict[str, Any]) -> dict[str, Any]:
    """Give every frame its share of what a run of several frames noted once.

    The C++ program notes the stages of a run once for all its frames, and how many
    they were in "batches". The time of such a stage is cut into equal parts, one for
    each frame, so the stages still add up to what the run took.
    """
    batches = record.get("batches", [])
    if all(frames == 1 for frames in batches):
        return record
    stamps = dict(record["stamps"])
    for stage in PER_RUN:
        stamps[stage] = [
            (start + part * (end - start) / n, start + (part + 1) * (end - start) / n)
            for (start, end), n in zip(stamps[stage], batches, strict=True)
            for part in range(n)
        ]
    graphed = [
        one for one, n in zip(record["graphed"], batches, strict=True) for _ in range(n)
    ]
    return record | {"stamps": stamps, "graphed": graphed, "batches": []}


def _spans(record: dict[str, Any], stages: Sequence[str]) -> np.ndarray:
    """Return (stages, frames, 2), the start and end of every stage in seconds."""
    stamps = record["stamps"]
    frames = len(stamps.get("decode", []))
    for stage in stages:
        seen = len(stamps.get(stage, []))
        if seen != frames or not frames:
            raise SystemExit(
                f"The stage {stage} was seen {seen} times for {frames} frames; the "
                "program and this script do not fit together."
            )
    return np.array([stamps[stage] for stage in stages])


def _split(
    record: dict[str, Any], stages: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """Return the parts of the work on the stream, and what the host has besides.

    "call_rest" is the time from the start of `submit` to the outputs that no part
    takes; the outputs may be there before the program waits for them. With the input
    made on the GPU step by step the work starts while it is prepared, so the time is
    from the start of `preprocess`.

    Args:
        record: Of `run_program`.
        stages: The start and end of every stage in seconds, (frames, 2) each.
    """
    if not record["split"]:
        return {}
    if len(record["split"]) != len(stages["wait"]):
        raise SystemExit("The runs of the engine and their marks differ in number.")
    # the frames before the graph are split otherwise; they are not in the warm-up only
    count = len(record["split"][-1])
    rows = [row if len(row) == count else [np.nan] * count for row in record["split"]]
    parts = np.array(rows).T
    columns = dict(zip(SPLITS[len(parts)], parts, strict=True))
    first = stages["preprocess" if "kernel" in columns else "submit"]
    host = 1000 * (stages["wait"][:, 1] - first[:, 0])
    columns["call_rest"] = host - parts.sum(axis=0)
    return columns


def _latency(
    record: dict[str, Any], stages: dict[str, np.ndarray], end: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the latency of every frame and the time up to its tracks, in ms.

    A frame of a video is there when it is decoded. A live source gives it when it
    is due; its decoding is a part of its latency then.

    Args:
        record: Of `run_program` or of the C++ program.
        stages: The start and end of every stage in seconds, (frames, 2) each.
        end: Of the last stage of every frame.
    """
    decode, tracked = stages["decode"], stages["tracker"][:, 1]
    if "due" not in record["stamps"]:
        return 1000 * (end - decode[:, 0]), 1000 * (tracked - decode[:, 1])
    due = _spans(record, ("due",))[0, :, 0]
    decoding = decode[:, 1] - decode[:, 0]
    return 1000 * (decoding + end - due), 1000 * (tracked - due)


def _covered(spans: np.ndarray, start: float, end: float) -> float:
    """Return the seconds from `start` to `end` that are in one of the spans."""
    clipped = np.clip(spans.reshape(-1, 2), start, end)
    covered, until = 0.0, start
    for first, last in clipped[np.argsort(clipped[:, 0])]:
        covered += max(0.0, last - max(first, until))
        until = max(until, last)
    return float(covered)


def _unexplained(spans: np.ndarray, warmup: int) -> tuple[float, float]:
    """Return the seconds in which the program is in no stage, and all of them.

    They are counted from the last frame of the warm-up to the last one of all, each at
    the end of its last stage.

    Args:
        spans: Of the stages of the program itself, (stages, frames, 2).
        warmup: Frames at the start that are not counted.
    """
    ends = spans[..., 1].max(axis=0)
    seconds = float(ends[-1] - ends[warmup - 1])
    return seconds - _covered(spans, ends[warmup - 1], ends[-1]), seconds


def _milliseconds(spans: np.ndarray) -> np.ndarray:
    """Return how long every span took."""
    lengths: np.ndarray = 1000 * (spans[..., 1] - spans[..., 0])
    return lengths


def check_graph(record: dict[str, Any], graph: bool, warmup: int) -> None:
    """Stop unless the frames after the warm-up were run as `graph` says.

    A detector that cannot capture its work goes on without a graph, which would pass
    for a turn with one.
    """
    ran = per_frame(record).get("graphed", [])[warmup:]
    if ran and any(one != graph for one in ran):
        raise SystemExit(
            f"{sum(ran)} of {len(ran)} frames after the warm-up were run from a CUDA "
            f"graph; {'all' if graph else 'none'} of them should have been."
        )


def check_overlap(record: dict[str, Any], overlap: bool, warmup: int) -> None:
    """Stop unless the runs after the warm-up overlapped as `overlap` says.

    A run overlaps the next one if that is submitted before the outputs of the run are
    turned into detections. Only a `CudaDetector` can do this. A run is a frame, or a
    batch of them in the C++ program.
    """
    if not record.get("graphed"):
        return
    submit = record["stamps"]["submit"]
    batches = record.get("batches") or [1] * len(submit)
    first = np.cumsum([0, *batches[:-1]])  # the first frame of every run
    runs = [run for run in range(len(submit) - 1) if first[run] >= warmup]
    submitted = [submit[run + 1][0] for run in runs]
    used = [record["stamps"]["postprocess"][first[run]][0] for run in runs]
    overlapped = sum(a < b for a, b in zip(submitted, used, strict=True))
    if overlapped != (len(used) if overlap else 0):
        raise SystemExit(
            f"{overlapped} of {len(used)} runs after the warm-up overlapped the next "
            f"one; {'all' if overlap else 'none'} of them should have."
        )


def analyze(record: dict[str, Any], warmup: int) -> dict[str, Any]:
    """Sum up what one run of the program noted.

    Args:
        record: Of `run_program`; `encode` is there if a video was written.
        warmup: Frames at the start that are not counted, 1 or more.

    Returns:
        p50 and p95 of the stages and of the latency, throughput, the part of the
        time of the program that no stage explains, and the times around the frames.
    """
    record = per_frame(record)
    stages = [s for s in STAGES if s != "encode" or s in record["stamps"]]
    spans = _spans(record, stages)
    waits = (*HANDOVERS, "pace") if "due" in record["stamps"] else HANDOVERS
    handovers = _spans(record, waits)
    frames = spans.shape[1]
    if frames <= warmup:
        raise SystemExit(f"The video has {frames} frames, the warm-up {warmup}.")
    durations = _milliseconds(spans)
    columns = dict(zip(stages, durations, strict=True))
    columns |= dict(zip(waits, _milliseconds(handovers), strict=True))
    columns["detect"] = sum(
        columns[stage] for stage in ("preprocess", "submit", "wait", "postprocess")
    )
    of_stage = dict(zip(stages, spans, strict=True))
    columns |= _split(record, of_stage)
    end = spans[-1, :, 1]
    latency, to_tracks = _latency(record, of_stage, end)
    columns["queued"] = latency - durations.sum(axis=0)
    columns["to_tracks"] = to_tracks
    window = float(end[-1] - end[warmup - 1])
    own = [of_stage[s] for s in stages if s not in ("decode", "encode")]
    unexplained = _unexplained(np.array([*own, *handovers]), warmup)
    measured = {name: values[warmup:] for name, values in columns.items()}
    result = {
        "frames": frames - warmup,
        "stages": {name: _percentiles(v) for name, v in measured.items()},
        "latency": _percentiles(latency[warmup:])
        | {"p99": float(np.percentile(latency[warmup:], 99))},
        "throughput_fps": (frames - warmup) / window,
        "unexplained": {
            "ms_a_frame": 1000 * unexplained[0] / (frames - warmup),
            "share": unexplained[0] / unexplained[1],
        },
        "run_fps": frames / (record["run"][1] - record["run"][0]),
        "window": [float(end[warmup - 1]), float(end[-1])],
        "frames_ms": {n: v.round(4).tolist() for n, v in columns.items()},
    }
    if "model" in measured:
        result["levels"] = levels(measured["model"])
        result["model_share"] = float(measured["model"].sum() / (1000 * window))
    for name, key, factor in (("load", "load_s", 1), ("close", "close_ms", 1000)):
        for start, stop in record["stamps"].get(name, []):
            result[key] = factor * (stop - start)
    if record["tracks"]:
        result["tracks_a_frame"] = float(np.mean(record["tracks"][warmup:]))
    return result


def combine(trees: list[Any]) -> Any:
    """Join the numbers of the rounds: the median and the range of each.

    Dictionaries are joined key by key. A value that a round does not have is left
    out of the median of that key.
    """
    found = [tree for tree in trees if tree is not None]
    if not found:
        return None
    if isinstance(found[0], dict):
        keys = dict.fromkeys(key for tree in found for key in tree)
        return {key: combine([tree.get(key) for tree in found]) for key in keys}
    values = np.array(found, float)
    return {
        "median": float(np.median(values)),
        "min": float(values.min()),
        "max": float(values.max()),
        "rounds": len(found),
    }


def summary(rounds: list[dict[str, Any]]) -> dict[str, Any]:
    """Join the rounds that nothing disturbed, or all of them if every one was."""
    clean = [one for one in rounds if not one["disturbed"]] or rounds
    skipped = ("frames_ms", "window", "stamps_ms", "levels")
    results = [
        {k: v for k, v in one["result"].items() if k not in skipped} for one in clean
    ]
    return {
        "rounds_used": len(clean),
        "rounds_disturbed": sum(bool(one["disturbed"]) for one in rounds),
        **combine(results),
        "resources": combine([one["resources"] for one in clean]),
        "program_fps": combine([one["program_fps"] for one in clean]),
    }


def busy_processes(percent: float = 50) -> list[str]:
    """Return the processes that use more than `percent` of a CPU over a second."""

    def times() -> dict[int, float]:
        found = {}
        for entry in os.listdir("/proc"):
            if entry.isdigit() and int(entry) != os.getpid():
                with suppress(OSError):  # it ended
                    found[int(entry)] = usage.cpu_seconds(entry)
        return found

    before, start = times(), time.perf_counter()
    time.sleep(1)
    after, seconds = times(), time.perf_counter() - start
    busy = []
    for pid, used in after.items():
        share = 100 * (used - before.get(pid, used)) / seconds
        if share > percent:
            name = Path(f"/proc/{pid}/comm").read_text().strip()
            busy.append(f"{name} ({pid}) {share:.0f}%")
    return busy


def host_cpu() -> float | None:
    """Return the CPU use of the Windows machine around WSL; None elsewhere."""
    if not POWERSHELL.exists():
        return None
    command = [str(POWERSHELL), "-NoProfile", "-NonInteractive", "-Command", HOST_CPU]
    done = subprocess.run(command, capture_output=True, text=True, cwd="/mnt/c")
    text = done.stdout.strip()
    return float(text) if text.isdigit() else None


def busy_reasons(max_host_cpu: float) -> tuple[list[str], dict[str, Any]]:
    """Return why the machine is not free, and what was seen."""
    state = gpu_state()
    reasons = []
    if int(state["memory.used"]) > BUSY_MIB:
        reasons.append(f"{state['memory.used']} MiB of GPU memory are in use")
    reasons += busy_processes()
    host = host_cpu()
    if host is not None and host > max_host_cpu:
        reasons.append(f"the CPUs of the Windows machine are {host:.0f}% busy")
    return reasons, {**state, "host_cpu_percent": host}


class Plan(NamedTuple):
    """How the cases are run."""

    rounds: int
    warmup: int
    max_host_cpu: float = 20  # percent of all CPUs, before and after a turn
    max_other_cores: float = 1.0  # CPUs used by others during a turn
    wait: float = 600  # seconds to wait for a free machine
    events: bool = True  # CUDA events split the work of the GPU


class Case(NamedTuple):
    """One thing that is measured: an engine on a video, written or not."""

    name: str
    config: str  # its file
    output: str | None  # the video it writes
    cpu: bool = False  # the input is made on the CPU even if it could be on the GPU
    graph: bool = True  # an input made on the GPU may be run from a CUDA graph
    overlap: bool = True  # the GPU may work on a frame during the one before
    program: str | None = None  # the C++ program; None for the Python one
    real_time: bool = False  # the frames are taken at the rate of the video


def wait_until_free(plan: Plan) -> dict[str, Any]:
    """Wait until the machine is free; stop if it is not after `plan.wait` seconds."""
    until = time.monotonic() + plan.wait
    while True:
        reasons, seen = busy_reasons(plan.max_host_cpu)
        if not reasons:
            return seen
        if time.monotonic() > until:
            raise SystemExit(f"The machine is not free: {'; '.join(reasons)}.")
        print(f"waiting: {'; '.join(reasons)}", flush=True)
        time.sleep(10)


def plain_command(case: Case) -> list[str]:
    """Return the command of the program of a case as it is."""
    program = [case.program] if case.program else [sys.executable]
    if not case.program:
        program.append(str(ROOT / "inference.py"))
    return [*program, "--infer_cfg", case.config]


def child_command(case: Case, record: Path, events: bool = True) -> list[str]:
    """Return the command of a turn that writes its times to the file `record`."""
    if case.program:
        command = [*plain_command(case), "--record", str(record)]
    else:
        command = [sys.executable, "-m", "scripts.bench_program", "--child"]
        command += [case.config, str(record)]
        if case.cpu:
            command.append("--cpu-preprocess")
        if not case.graph:
            command.append("--no-graph")
        if not events:
            command.append("--no-events")
    if not case.overlap:
        command.append("--no-overlap")
    if case.real_time:
        command.append("--real-time")
    return command


def _program_fps(log: str) -> float:
    """Return the number of the line that the program logs at its end."""
    found = PROGRAM_LINE.search(log)
    if not found:
        raise SystemExit(f"The program did not finish:\n{log[-3000:]}")
    return float(found.group(2))


def take_turn(case: Case, plan: Plan, folder: Path) -> dict[str, Any]:
    """Run one case once and watch it."""
    before = wait_until_free(plan)
    record_path, log = folder / "record.json", folder / "log.txt"
    launched = time.perf_counter()
    watched = usage.watch(child_command(case, record_path, plan.events), log)
    if watched.returncode:
        raise SystemExit(f"{case.name} failed:\n{log.read_text()[-3000:]}")
    record = json.loads(record_path.read_text())
    check_graph(record, case.graph, plan.warmup)
    check_overlap(record, case.overlap, plan.warmup)
    result = analyze(record, plan.warmup)
    result["load_s"] = result.get("load_s", 0) + record["import_s"]
    # from the start of the command to the tracks of the first frame
    result["first_frame_s"] = record["stamps"]["tracker"][0][1] - launched
    origin = record["run"][0]
    result["stamps_ms"] = {
        stage: [[round(1000 * (a - origin), 3), round(1000 * (b - origin), 3)]
                for a, b in spans]
        for stage, spans in record["stamps"].items()
    }  # fmt: skip
    start, end = result["window"]
    before_mib = int(before["memory.used"])
    resources = usage.summarize(watched, start, end, before_mib)
    time.sleep(2)  # the counters of the machine still hold the turn
    disturbed, after = busy_reasons(plan.max_host_cpu)
    others = resources["run"]["other_cpu_cores"]
    if others > plan.max_other_cores:
        disturbed.append(f"others used {others:.1f} CPUs during the turn")
    return {
        "disturbed": disturbed,
        "program_fps": _program_fps(log.read_text()),
        "result": result,
        "resources": resources,
        "before": before,
        "after": after,
    }


def measure(
    names: Sequence[str], rounds: int, take: Callable[[str], dict[str, Any]]
) -> dict[str, list[dict[str, Any]]]:
    """Take turns; a disturbed turn is run again, and both are kept.

    Args:
        names: Of the things to measure, in the order of a round.
        rounds: The number of rounds.
        take: Measures the thing of a name once; "disturbed" of what it returns
            says what else ran, if anything did.
    """
    measured: dict[str, list[dict[str, Any]]] = {name: [] for name in names}
    for number in range(1, rounds + 1):
        for name in names:
            for _ in range(1 + RERUNS):
                one = {"round": number, **take(name)}
                measured[name].append(one)
                print(_line(name, one), flush=True)
                if not one["disturbed"]:
                    break
    return measured


def _line(name: str, one: dict[str, Any]) -> str:
    """Say in one line what a turn measured."""
    text = f"round {one['round']} {name}: {one['program_fps']:.1f} frames a second"
    if "result" in one:
        result = one["result"]
        text += (
            f", latency p50 {result['latency']['p50']:.2f} ms, "
            f"{result['throughput_fps']:.1f} after the warm-up, unexplained "
            f"{100 * result['unexplained']['share']:.1f}%"
        )
    else:
        text += f", process {one['process_s']:.2f} s"
    if one["disturbed"]:
        text += f"; DISTURBED: {'; '.join(one['disturbed'])}"
    return text


def same_videos(one: str, other: str) -> bool:
    """Whether two videos have the same frames, and at least one."""
    captures = cv2.VideoCapture(one), cv2.VideoCapture(other)
    frames = 0
    try:
        while True:
            (found, frame), (also, twin) = (capture.read() for capture in captures)
            if found != also or (found and not np.array_equal(frame, twin)):
                return False
            if not found:
                return frames > 0
            frames += 1
    finally:
        for capture in captures:
            capture.release()


def _plain_run(command: list[str], log: Path) -> None:
    with log.open("w") as output:
        done = subprocess.run(command, stdout=output, stderr=output)
    if done.returncode:
        raise SystemExit(f"{command[1:]} failed:\n{log.read_text()[-3000:]}")


def cost_turn(case: Case, plan: Plan, folder: Path, variant: str) -> dict[str, Any]:
    """Run a case once as one of `VARIANTS`, after "program" has run at least once.

    The video of "program" is kept, and the others are compared with it.
    """
    assert case.output is not None
    wait_until_free(plan)
    log = folder / "log.txt"
    command = child_command(case, folder / "record.json", variant != "timers")
    if variant == "program":
        command = plain_command(case)
    start = time.perf_counter()
    if variant == "sampled":
        if usage.watch(command, log).returncode:
            raise SystemExit(f"{case.name} failed:\n{log.read_text()[-3000:]}")
    else:
        _plain_run(command, log)
    seconds = time.perf_counter() - start
    program = folder / "program.mp4"
    one: dict[str, Any] = {"program_fps": _program_fps(log.read_text())}
    one["process_s"] = seconds
    if variant == "program":
        Path(case.output).replace(program)
    else:
        one["same_video"] = same_videos(str(program), case.output)
    time.sleep(2)  # the counters of the machine still hold the turn
    one["disturbed"], _ = busy_reasons(plan.max_host_cpu)
    return one


def measure_cost(case: Case, plan: Plan, folder: Path) -> dict[str, Any]:
    """Compare the program as it is with the measured one, taking turns."""
    take = partial(cost_turn, case, plan, folder)
    measured = measure(CPP_VARIANTS if case.program else VARIANTS, plan.rounds, take)
    joined = {}
    for name, ran in measured.items():
        clean = [one for one in ran if not one["disturbed"]] or ran
        joined[name] = combine(
            [{k: one[k] for k in ("program_fps", "process_s")} for one in clean]
        )
    same = all(one.get("same_video", True) for ran in measured.values() for one in ran)
    return {
        "case": case.name,
        "same_video": same,
        "variants": joined,
        "rounds": measured,
    }


def video_facts(path: str) -> dict[str, Any]:
    """Return what the file of a video says about it."""
    capture = cv2.VideoCapture(path)
    code = int(capture.get(cv2.CAP_PROP_FOURCC))
    facts: dict[str, Any] = {
        "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": capture.get(cv2.CAP_PROP_FPS),
        "frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        "codec": "".join(chr((code >> 8 * i) & 255) for i in range(4)),
    }
    capture.release()
    if facts["frames"] > 0 and facts["fps"] > 0:
        seconds = facts["frames"] / facts["fps"]
        facts["mbit_s"] = round(Path(path).stat().st_size * 8 / seconds / 1e6, 2)
    return facts


def _turns(case: Case, options: argparse.Namespace) -> list[Case]:
    """Return a case and what takes turns with it."""
    cases = [case]
    if options.compare_no_overlap:
        cases.append(case._replace(name=f"{case.name}, no overlap", overlap=False))
    if options.compare_no_graph:
        cases.append(case._replace(name=f"{case.name}, no graph", graph=False))
    if options.compare_cpu:
        cases.append(case._replace(name=f"{case.name}, CPU input", cpu=True))
    if options.cpp:
        program = str(options.cpp.resolve())
        cases.append(case._replace(name=f"{case.name}, C++", program=program))
        if options.compare_no_overlap:
            name = f"{case.name}, C++, no overlap"
            cases.append(cases[-1]._replace(name=name, overlap=False))
    return cases


def make_cases(options: argparse.Namespace, folder: Path) -> list[Case]:
    """Write the config file of every case."""
    base = yaml.safe_load(options.infer_cfg.read_text())
    saves = {"on": [True], "off": [False], "both": [True, False]}[options.save_video]
    cases: list[Case] = []
    for model, engine in options.run:
        for video in options.video:
            for save in saves:
                name = f"{Path(engine).stem} {Path(video).stem} "
                name += "written" if save else "not written"
                number = len(cases)
                output = str(folder / f"{number}.mp4")
                config = {
                    **base,
                    "tracker": {**(base.get("tracker") or {}), "skip_frame": 0},
                    "detector": {
                        **base["detector"],
                        "model": str(Path(model).resolve()),
                        "engine": str(Path(engine).resolve()),
                    },
                    "input_video": str(Path(video).resolve()),
                    "save_video": save,
                    "save_video_path": output,
                }
                path = folder / f"{number}.yaml"
                path.write_text(yaml.safe_dump(config))
                case = Case(name, str(path), output if save else None)
                if options.real_time:
                    case = case._replace(real_time=True, overlap=False)
                cases += _turns(case, options)
    if len({case.name for case in cases}) != len(cases):
        raise SystemExit("The engine files and the videos need different names.")
    return cases


def _cell(value: dict[str, float] | None, digits: int = 2) -> str:
    if value is None:
        return "-"
    low, high = value["min"], value["max"]
    return f"{value['median']:.{digits}f} ({low:.{digits}f}-{high:.{digits}f})"


def _table(name: str, one: dict[str, Any]) -> str:
    """Lay out the summary of one case."""
    lines = [
        f"== {name}: {one['rounds_used']} rounds, median (range)",
        f"{'':18}{'p50 ms':>22}{'p95 ms':>22}",
    ]
    rows = {**one["stages"], "latency": one["latency"]}
    for stage, value in rows.items():
        lines.append(f"{stage:18}{_cell(value['p50']):>22}{_cell(value['p95']):>22}")
    lines.append(f"latency p99 ms: {_cell(one['latency']['p99'])}")
    lines.append(f"first frame done after s: {_cell(one.get('first_frame_s'))}")
    lines.append(f"throughput, frames a second: {_cell(one['throughput_fps'], 1)}")
    share = one["unexplained"]["share"]["median"]
    lines.append(
        f"unexplained: {_cell(one['unexplained']['ms_a_frame'])} ms a frame, "
        f"{100 * share:.1f}% of the time"
    )
    window = one["resources"]["window"]
    keys = ("ram_peak_mib", "pss_peak_mib", "cpu_mean_percent", "vram_peak_mib")
    for key in keys:
        lines.append(f"{key}: {_cell(window.get(key), 0)}")
    lines.append(f"gpu_busy_mean_percent: {_cell(window.get('gpu_busy_mean_percent'))}")
    return "\n".join(lines)


def _contradiction(options: argparse.Namespace) -> str | None:
    """Say what is wrong with the options together, if anything is."""
    if min(options.rounds, options.warmup) < 1:
        return "--rounds and --warmup need 1 or more"
    if options.cost and options.save_video == "off":
        return "--cost compares the videos; --save-video off writes none"
    if options.real_time and options.cost:
        return "--cost runs the program as it is, which has no --real-time"
    if options.real_time and options.compare_no_overlap:
        return "--real-time has no overlap to compare with"
    if options.cpp and not options.cpp.is_file():
        return f"there is no program {options.cpp}"
    return None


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
    parser.add_argument(
        "--video", action="append", required=True, help="input; may be repeated"
    )
    parser.add_argument(
        "--infer-cfg",
        type=Path,
        default=Path("inference.yaml"),
        help="its tracker settings and score threshold are used",
    )
    parser.add_argument("--save-video", choices=("on", "off", "both"), default="both")
    parser.add_argument(
        "--compare-cpu",
        action="store_true",
        help="run every case also with the input prepared on the CPU, in turns",
    )
    parser.add_argument(
        "--compare-no-graph",
        action="store_true",
        help="run every case also without CUDA graphs, in turns",
    )
    parser.add_argument(
        "--compare-no-overlap",
        action="store_true",
        help="run every case also with each frame finished before the next, in turns",
    )
    parser.add_argument(
        "--cpp",
        type=Path,
        help="the C++ program; every case takes turns with it, without CUDA events",
    )
    parser.add_argument(
        "--real-time",
        action="store_true",
        help="take the frames at the rate of the video, without overlap",
    )
    parser.add_argument(
        "--no-events",
        action="store_true",
        help="queue no CUDA events; the work of the GPU is then not split",
    )
    parser.add_argument("--rounds", type=int, default=5, help="turns of each case")
    parser.add_argument("--warmup", type=int, default=100, help="frames not timed")
    parser.add_argument(
        "--max-host-cpu",
        type=float,
        default=Plan._field_defaults["max_host_cpu"],
        help="on WSL: CPU use of Windows, in percent, above which the machine is busy",
    )
    parser.add_argument(
        "--cost",
        action="store_true",
        help="compare the program as it is with the measured one, on the first case",
    )
    parser.add_argument("--output", type=Path, help="write the numbers to this JSON")
    options = parser.parse_args(arguments)
    if wrong := _contradiction(options):
        parser.error(wrong)
    return options


def _costs(cases: list[Case], plan: Plan, folder: Path) -> dict[str, Any]:
    """Measure what the measurement costs, on the first written case of each
    program."""
    first: dict[str, Case] = {}
    for case in cases:
        if case.output:
            first.setdefault("cost_cpp" if case.program else "cost", case)
    costs = {}
    for key, case in first.items():
        costs[key] = measure_cost(case, plan, folder)
        print(json.dumps({**costs[key], "rounds": None}, indent=2))
    return costs


def make_plan(options: argparse.Namespace) -> Plan:
    """Return how the cases are run; beside the C++ program without events, as it
    queues none."""
    events = not (options.no_events or options.cpp)
    plan = Plan(options.rounds, options.warmup, options.max_host_cpu)
    return plan._replace(events=events)


def main(arguments: Sequence[str] | None = None) -> None:
    """Run the measurement with the arguments of the command line."""
    options = _arguments(arguments)
    plan = make_plan(options)
    report: dict[str, Any] = {
        "python": platform.python_version(),
        "opencv": cv2.__version__,
        "videos": {Path(video).name: video_facts(video) for video in options.video},
        "warmup": options.warmup,
    }
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        cases = make_cases(options, folder)
        report["gpu"] = gpu_state()
        if options.cost:
            report |= _costs(cases, plan, folder)
        else:
            by_name = {case.name: case for case in cases}
            measured = measure(
                list(by_name),
                plan.rounds,
                lambda name: take_turn(by_name[name], plan, folder),
            )
            report["cases"] = {
                case: {"summary": summary(rounds), "rounds": rounds}
                for case, rounds in measured.items()
            }
            for case, one in report["cases"].items():
                print(_table(case, one["summary"]))
    if options.output:
        options.output.write_text(json.dumps(report))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--child"]:
        child(sys.argv[2:])
    else:
        main()
