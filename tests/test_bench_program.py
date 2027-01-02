"""`scripts/bench_program.py` and `scripts/usage.py`, with an engine that is not one.

The program itself runs on a small video made here; its detector is the real one of a
model, with an engine that has the parts of `TrtEngine` and finds one car.
"""

import json
import sys
import types
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import yaml

from motkit import detection, program, video
from motkit.config import read_config
from motkit.detection import cuda_detector, resample
from motkit.detection.cuda_detector import CudaDetector
from motkit.detection.detector import ModelDetector
from motkit.detection.model import ModelSpec
from motkit.detection.preprocess import Scale, preprocess
from scripts import bench_program, usage

MODEL = ModelSpec(("car",), 32, 64, "letterbox", 114, "bgr", 1, 0.65, "cv2")
PILLOW_MODEL = ModelSpec(("car",), 32, 64, "stretch", None, "rgb", 255, None, "pil")
SIZE = (128, 64)  # width, height
FRAMES = 6
GPU_ROW = "900, 50, 2505, 11201, 200.5, 60"
STAGES = bench_program.STAGES


# what the parts of the engine and of the preprocessor did, and where marks were put
done: list[str] = []


class Engine:
    """The parts that `TrtEngine` makes a call of; it finds one car."""

    input_shape = (1, 3, 32, 64)
    input_type = np.dtype(np.float32)
    classes = 1
    input_address = 1234

    def __init__(self, path: str = "") -> None:
        self._stream = self.stream = "stream"

    def __call__(self, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self._copy_in(images)
        self.submit()
        return self.read()

    def read(self) -> tuple[np.ndarray, np.ndarray]:
        self.copy_out()
        self.wait()
        return self.fetch()

    def copy_out(self) -> None:
        pass

    def fetch(self) -> tuple[np.ndarray, np.ndarray]:
        return self._read("boxes"), self._read("scores")

    def _copy_in(self, images: np.ndarray) -> None:
        done.append("copy_in")

    def submit(self) -> None:
        done.append("run")

    def wait(self) -> None:
        done.append("wait")

    def _read(self, name: str) -> np.ndarray:
        found = {"boxes": [[[4, 4, 40, 28]]], "scores": [[[0.9]]]}
        return np.array(found[name], np.float32)


class Preprocessor:
    """The parts of `CudaPreprocessor` that are timed."""

    def __init__(self, model: ModelSpec, stream: Any, destination: int) -> None:
        self._model = model

    def submit(self, image: np.ndarray) -> Scale:
        scale = self.stage(image)
        self.queue()
        return scale

    def queue(self) -> None:
        self._send(None)
        self._launch(None)

    def stage(self, image: np.ndarray) -> Scale:
        height, width = image.shape[:2]
        return Scale(self._model.width / width, self._model.height / height)

    def _send(self, size: None) -> None:
        done.append("send")

    def _launch(self, size: None) -> None:
        done.append("kernel")


class Graph:
    """A `CudaGraph` that notes its launches; its capture does the work once."""

    def __init__(self, stream: Any, work: Any, uses: tuple) -> None:
        work()

    def launch(self) -> None:
        done.append("launch")


class Marks:
    """Notes the points in `done`; the work between them takes fixed times."""

    def __init__(self) -> None:
        self._queued = 0
        self.paused = False

    def record(self, stream: Any) -> None:
        if self.paused:
            return
        assert stream == "stream"
        done.append("mark")
        self._queued += 1

    def split(self) -> list[float]:
        points, self._queued = self._queued, 0
        return {2: [3.0], 4: [1.0, 2.0, 0.5], 5: [1.0, 0.25, 2.0, 0.5]}[points]


# the order of the marks and of the work of one frame
ON_CPU = ["mark", "copy_in", "mark", "run", "mark", "mark", "wait"]
ON_GPU = ["mark", "send", "mark", "kernel", "mark", "run", "mark", "mark", "wait"]
CAPTURE = ["send", "kernel", "run"]  # what the graph takes, without marks
FROM_GRAPH = ["mark", "launch", "mark", "wait"]


def _cuda_modules(monkeypatch: pytest.MonkeyPatch, **modules: Any) -> None:
    """Stand in for modules of `detection` that need a GPU."""
    for name, contents in modules.items():
        stub = types.ModuleType(f"motkit.detection.{name}")
        vars(stub).update(contents)
        monkeypatch.setitem(sys.modules, f"motkit.detection.{name}", stub)
        monkeypatch.setattr(detection, name, stub, raising=False)


def _make_video(path: Path, shade: int = 0) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), 30, SIZE)
    for number in range(FRAMES):
        writer.write(np.full((SIZE[1], SIZE[0], 3), shade + 20 * number, np.uint8))
    writer.release()


def _config(folder: Path, out: str, save: bool = True) -> str:
    path = folder / f"{out}.yaml"
    values = {
        "tracker": {},
        "detector": {"model": "m.yaml", "engine": "m.engine", "score_thr": 0.4},
        "input_video": str(folder / "in.mp4"),
        "save_video": save,
        "save_video_path": str(folder / out),
    }
    path.write_text(yaml.safe_dump(values))
    return str(path)


@pytest.fixture
def measured(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Run the program on a video in `tmp_path`, noting its stages."""
    _make_video(tmp_path / "in.mp4")
    marks = Marks()

    def run(save: bool = True, real_time: bool = False) -> dict[str, Any]:
        done.clear()
        recorder = bench_program.Recorder()
        engine = bench_program.timed_engine(Engine, recorder, lambda: marks)
        monkeypatch.setattr(
            program,
            "load_detector",
            lambda section: ModelDetector(MODEL, engine("m"), section.score_thr),
        )
        config = _config(tmp_path, "measured.mp4", save)
        return bench_program.run_program(config, recorder, real_time)

    return run


@pytest.mark.parametrize("save", [True, False])
def test_every_frame_is_in_every_stage_once_and_in_order(
    measured: Any, save: bool
) -> None:
    record = measured(save)

    stages = STAGES if save else STAGES[:-1]
    stamps = record["stamps"]
    for stage in (*stages, "read", "write"):
        assert len(stamps[stage]) == FRAMES
    assert ("encode" in stamps) == save
    for number in range(FRAMES):
        times = [time for stage in stages for time in stamps[stage][number]]
        assert times == sorted(times)
        assert stamps["decode"][number][1] <= stamps["read"][number][1]
        assert stamps["drawing"][number][1] <= stamps["write"][number][0]
    assert done == ON_CPU * FRAMES
    assert record["split"] == [[1.0, 2.0, 0.5]] * FRAMES
    assert record["tracks"] == [0] + [1] * (FRAMES - 1)  # confirmed on its second frame
    assert bench_program.analyze(record, warmup=2)["frames"] == FRAMES - 2


@pytest.mark.parametrize("overlap", [True, False])
@pytest.mark.parametrize("graph", [True, False])
def test_an_input_made_on_the_gpu_is_in_the_same_stages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, graph: bool, overlap: bool
) -> None:
    if not overlap:
        monkeypatch.setattr(program, "look_ahead", iter)
    _make_video(tmp_path / "in.mp4")
    recorder = bench_program.Recorder()
    marks = Marks()
    engine = bench_program.timed_engine(Engine, recorder, lambda: marks)
    preprocessor = bench_program.timed_preprocessor(Preprocessor, lambda: marks)
    detector = bench_program.timed_detector(
        CudaDetector, recorder, lambda: marks, graph
    )
    _cuda_modules(
        monkeypatch,
        cuda_preprocess={"CudaPreprocessor": preprocessor},
        cuda_graph={"CudaGraph": Graph},
    )
    monkeypatch.setattr(
        program,
        "load_detector",
        lambda section: detector(PILLOW_MODEL, engine("m"), section.score_thr),
    )
    done.clear()

    record = bench_program.run_program(_config(tmp_path, "measured.mp4"), recorder)

    later = FRAMES - 1  # the first frame is run step by step
    if graph:
        assert done == ON_GPU + CAPTURE + FROM_GRAPH * later
        assert record["split"] == [[1.0, 0.25, 2.0, 0.5]] + [[3.0]] * later
    else:
        assert done == ON_GPU * FRAMES
        assert record["split"] == [[1.0, 0.25, 2.0, 0.5]] * FRAMES
    assert record["graphed"] == [False] + [graph] * later
    stamps = record["stamps"]
    assert [len(stamps[stage]) for stage in STAGES] == [FRAMES] * len(STAGES)
    for number in range(FRAMES):
        times = [time for stage in STAGES for time in stamps[stage][number]]
        assert times == sorted(times)
    bench_program.check_graph(record, graph, warmup=2)
    bench_program.check_overlap(record, overlap, warmup=2)
    with pytest.raises(SystemExit, match="overlapped the next one"):
        bench_program.check_overlap(record, not overlap, warmup=2)
    result = bench_program.analyze(record, warmup=2)
    part, taken = ("graph", 3.0) if graph else ("kernel", 0.25)
    assert result["stages"][part]["p50"] == pytest.approx(taken)
    assert ("kernel" in result["stages"]) != graph


@pytest.mark.parametrize(
    ("graphed", "graph"),
    [([False, True, False], True), ([False, False, False], True), ([True] * 3, False)],
)
def test_a_turn_whose_frames_did_not_run_as_its_case_says_stops(
    graphed: list, graph: bool
) -> None:
    with pytest.raises(SystemExit, match="frames after the warm-up"):
        bench_program.check_graph({"graphed": graphed}, graph, warmup=1)


@pytest.mark.parametrize(
    ("flags", "work"),
    [
        ([], ["send", "kernel", "run", "wait"]),
        (["--no-graph"], ["send", "kernel", "run", "wait"]),
        (["--no-graph", "--no-overlap"], ["send", "kernel", "run", "wait"]),
        (["--cpu-preprocess"], ["copy_in", "run", "wait"]),
    ],
)
def test_a_turn_runs_the_program_with_its_input_on_the_gpu_or_the_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flags: list, work: list
) -> None:
    _make_video(tmp_path / "in.mp4")
    model = {**PILLOW_MODEL._asdict(), "classes": ["car"]}
    (tmp_path / "m.yaml").write_text(yaml.safe_dump(model))
    config = Path(_config(tmp_path, "out.mp4"))
    values = yaml.safe_load(config.read_text())
    values["detector"]["model"] = str(tmp_path / "m.yaml")
    config.write_text(yaml.safe_dump(values))
    _cuda_modules(
        monkeypatch,
        trt_engine={"TrtEngine": Engine},
        cuda_preprocess={"CudaPreprocessor": Preprocessor},
        cuda_graph={"CudaGraph": Graph},
    )
    monkeypatch.setattr(resample, "runs_on_gpu", resample.runs_on_gpu)
    monkeypatch.setattr(cuda_detector, "CudaDetector", CudaDetector)  # put back
    monkeypatch.setattr(program, "look_ahead", program.look_ahead)
    done.clear()

    bench_program.child(
        [str(config), str(tmp_path / "record.json"), "--no-events", *flags]
    )

    if not flags:  # one frame step by step, then from the graph
        work = work + CAPTURE + ["launch", "wait"] * (FRAMES - 1)
    else:
        work = work * FRAMES
    assert done == work
    record = json.loads((tmp_path / "record.json").read_text())
    assert len(record["stamps"]["preprocess"]) == FRAMES
    assert record["split"] == []
    bench_program.check_overlap(record, "--no-overlap" not in flags, warmup=1)


def test_the_measured_program_writes_what_the_program_writes(
    measured: Any, tmp_path: Path
) -> None:
    measured()
    config = read_config(_config(tmp_path, "plain.mp4"))
    program.run(config, lambda section: ModelDetector(MODEL, Engine(), 0.4))

    plain, timed = str(tmp_path / "plain.mp4"), str(tmp_path / "measured.mp4")
    assert bench_program.same_videos(plain, timed)


def test_the_program_is_as_it_was_after_a_measurement(measured: Any) -> None:
    tracker, draw = program.Tracker, program.draw_tracks
    methods = video.Video.frames, video.Output.write
    writer = cv2.VideoWriter

    measured()

    assert program.open_video is video.open_video
    assert program.open_output is video.open_output
    assert (video.Video.frames, video.Output.write) == methods
    assert cv2.VideoWriter is writer
    assert program.Tracker is tracker and program.draw_tracks is draw


def test_videos_that_differ_are_not_the_same(tmp_path: Path) -> None:
    _make_video(tmp_path / "one.mp4")
    _make_video(tmp_path / "other.mp4", shade=60)

    one, other = str(tmp_path / "one.mp4"), str(tmp_path / "other.mp4")
    assert bench_program.same_videos(one, one)
    assert not bench_program.same_videos(one, other)
    assert not bench_program.same_videos(one, str(tmp_path / "none.mp4"))


def _record() -> dict[str, Any]:
    """Four frames that start 10 ms apart and take 25 ms, so they overlap."""
    offsets = {  # of each stage in its frame, milliseconds
        "decode": (0, 2),
        "read": (1, 2),
        "preprocess": (2, 6),
        "submit": (6, 8),
        "wait": (8, 16),
        "postprocess": (16, 17),
        "tracker": (18, 19),  # 1 ms in no stage before it
        "drawing": (19, 20),
        "write": (22, 23),  # and 2 ms here
        "encode": (22, 25),
    }
    stamps = {
        stage: [[1 + (10 * n + a) / 1000, 1 + (10 * n + b) / 1000] for n in range(4)]
        for stage, (a, b) in offsets.items()
    }
    stamps["load"] = [[0, 0.5]]
    stamps["close"] = [[1.9, 1.904]]
    split = [[2.0, 6.0, 1.0]] * 4
    return {"run": [0, 2], "stamps": stamps, "split": split, "tracks": [0, 2, 3, 4]}


def test_the_parts_of_an_input_made_on_the_gpu() -> None:
    record = {**_record(), "split": [[1.0, 0.5, 6.0, 1.0]] * 4}

    stages = bench_program.analyze(record, warmup=1)["stages"]

    assert stages["copy_to_gpu"]["p50"] == pytest.approx(1)
    assert stages["kernel"]["p50"] == pytest.approx(0.5)
    assert stages["model"]["p50"] == pytest.approx(6)
    assert stages["copy_from_gpu"]["p50"] == pytest.approx(1)
    assert stages["call_rest"]["p50"] == pytest.approx(5.5)  # of 4 + 10 ms
    assert stages["detect"]["p50"] == pytest.approx(15)  # 4 + 10 + 1


def test_latency_throughput_and_the_unexplained_rest() -> None:
    result = bench_program.analyze(_record(), warmup=1)

    assert result["frames"] == 3
    assert result["latency"] == pytest.approx({"p50": 25, "p95": 25, "p99": 25})
    assert result["throughput_fps"] == pytest.approx(100)  # not 1000 / 25
    assert result["stages"]["queued"]["p50"] == pytest.approx(3)
    assert result["stages"]["to_tracks"]["p50"] == pytest.approx(17)  # 2 to 19
    assert result["stages"]["submit"]["p50"] == pytest.approx(2)
    assert result["stages"]["wait"]["p50"] == pytest.approx(8)
    assert result["stages"]["model"]["p50"] == pytest.approx(6)
    assert result["stages"]["call_rest"]["p50"] == pytest.approx(1)
    assert result["stages"]["detect"]["p50"] == pytest.approx(15)  # 4 + 10 + 1
    assert result["model_share"] == pytest.approx(0.6)
    assert result["load_s"] == pytest.approx(0.5)
    assert result["close_ms"] == pytest.approx(4)
    assert result["run_fps"] == pytest.approx(2)
    assert result["tracks_a_frame"] == pytest.approx(3)


def test_the_time_in_which_the_program_is_in_no_stage_is_unexplained() -> None:
    record = _record()
    for spans in record["stamps"].values():  # 50 ms apart: nothing overlaps
        for number, span in enumerate(spans):
            span[:] = [time + 0.04 * number for time in span]

    result = bench_program.analyze(record, warmup=1)

    # the 3 ms between the stages of a frame and the 28 ms until the next one is read;
    # that a frame is decoded or encoded in this time does not explain it
    assert result["unexplained"] == pytest.approx({"ms_a_frame": 31, "share": 31 / 50})
    assert result["stages"]["queued"]["p50"] == pytest.approx(3)

    # 10 ms apart, the next frame is worked on in those 3 ms; the last one has none
    overlapping = bench_program.analyze(_record(), warmup=1)["unexplained"]
    assert overlapping == pytest.approx({"ms_a_frame": 3 / 3, "share": 3 / 30})


def test_a_stage_that_is_not_seen_stops_the_analysis() -> None:
    record = _record()
    del record["stamps"]["tracker"]

    with pytest.raises(SystemExit, match="tracker was seen 0 times for 4 frames"):
        bench_program.analyze(record, warmup=1)


def test_the_levels_of_a_stage_are_told_apart() -> None:
    jitter = np.tile(np.linspace(-0.05, 0.05, 100), 2)
    times = np.repeat([2.35, 3.3, 4.75], [120, 60, 20]) + jitter

    found = bench_program.levels(times)

    assert found is not None
    assert [one["share"] for one in found] == pytest.approx([0.6, 0.3, 0.1])
    assert [one["p50"] for one in found] == pytest.approx([2.35, 3.3, 4.75], abs=0.05)


def test_one_level_with_a_tail_or_a_wide_spread_is_not_split() -> None:
    tail = 2.0 + np.random.default_rng(0).gamma(2, 0.3, 5000)
    flat = np.linspace(2, 5, 5000)

    assert bench_program.levels(tail) is None
    assert bench_program.levels(flat) is None
    assert bench_program.levels(np.full(10, 2.2)) is None


def test_the_numbers_of_the_rounds_are_joined_key_by_key() -> None:
    rounds = [
        {"a": {"b": 1}, "c": None},
        {"a": {"b": 5}, "c": {"d": 2}},
        {"a": {"b": 3}, "c": None},
    ]

    joined = bench_program.combine(rounds)

    assert joined["a"]["b"] == {"median": 3, "min": 1, "max": 5, "rounds": 3}
    assert joined["c"]["d"] == {"median": 2, "min": 2, "max": 2, "rounds": 1}


def test_a_disturbed_turn_is_run_again_and_kept() -> None:
    turns = iter([["a game"], [], *[["a game"]] * 3])

    def take(name: str) -> dict[str, Any]:
        return {"disturbed": next(turns), "program_fps": 1.0, "process_s": 1.0}

    measured = bench_program.measure(["case"], 2, take)

    assert [one["round"] for one in measured["case"]] == [1, 1, 2, 2, 2]


def test_the_sampler_sees_what_a_command_uses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = f"import time; print({GPU_ROW!r}, flush=True); time.sleep(60)"
    monkeypatch.setattr(usage, "GPU_COMMAND", [sys.executable, "-c", rows])
    script = (
        "import time\n"
        "held = bytearray(b'x') * (200 * 2**20)\n"
        "until = time.time() + 2\n"
        "while time.time() < until: pass\n"
        "print('done')"
    )

    watched = usage.watch([sys.executable, "-c", script], tmp_path / "log.txt")
    first, last = watched.samples[0].time, watched.samples[-1].time
    result = usage.summarize(watched, first, last, before_mib=400)

    assert watched.returncode == 0
    assert (tmp_path / "log.txt").read_text() == "done\n"
    run = result["run"]
    assert 200 <= run["ram_peak_mib"] < 400
    assert 200 <= run["pss_peak_mib"] < 400
    assert 50 < run["cpu_mean_percent"] < 130  # one CPU
    assert run["vram_peak_mib"] == 500


def test_every_case_gets_a_config_that_the_program_accepts(tmp_path: Path) -> None:
    options = bench_program._arguments(
        ["--run", "models/dfine_s.yaml", "a.engine", "--video", "v.mp4"]
    )

    cases = bench_program.make_cases(options, tmp_path)

    assert [case.name for case in cases] == ["a v written", "a v not written"]
    written, silent = (read_config(case.config) for case in cases)
    assert written.output_video == cases[0].output
    assert silent.output_video is None and cases[1].output is None
    assert written.tracking.skip_frame == 0
    assert written.detector.engine == str(Path("a.engine").resolve())


def test_every_case_can_take_turns_without_graphs(tmp_path: Path) -> None:
    options = bench_program._arguments(
        ["--run", "models/dfine_s.yaml", "a.engine", "--video", "v.mp4"]
        + ["--save-video", "off", "--compare-no-graph", "--compare-cpu"]
    )

    cases = bench_program.make_cases(options, tmp_path)

    assert [(case.name, case.cpu, case.graph) for case in cases] == [
        ("a v not written", False, True),
        ("a v not written, no graph", False, False),
        ("a v not written, CPU input", True, True),
    ]
    record = tmp_path / "r.json"
    assert "--no-graph" not in bench_program.child_command(cases[0], record)
    assert "--no-graph" in bench_program.child_command(cases[1], record)


def test_every_case_can_take_turns_without_overlap(tmp_path: Path) -> None:
    options = bench_program._arguments(
        ["--run", "models/dfine_s.yaml", "a.engine", "--video", "v.mp4"]
        + ["--save-video", "on", "--compare-no-overlap"]
    )

    cases = bench_program.make_cases(options, tmp_path)

    assert [(case.name, case.overlap) for case in cases] == [
        ("a v written", True),
        ("a v written, no overlap", False),
    ]
    record = tmp_path / "r.json"
    assert "--no-overlap" not in bench_program.child_command(cases[0], record)
    assert "--no-overlap" in bench_program.child_command(cases[1], record)


def test_every_case_can_take_turns_with_its_input_made_on_the_cpu(
    tmp_path: Path,
) -> None:
    options = bench_program._arguments(
        ["--run", "models/dfine_s.yaml", "a.engine", "--video", "v.mp4"]
        + ["--compare-cpu"]
    )

    cases = bench_program.make_cases(options, tmp_path)

    assert [(case.name, case.cpu) for case in cases] == [
        ("a v written", False),
        ("a v written, CPU input", True),
        ("a v not written", False),
        ("a v not written, CPU input", True),
    ]
    assert cases[0].config == cases[1].config  # the same program on the same files
    record = tmp_path / "r.json"
    assert "--cpu-preprocess" not in bench_program.child_command(cases[0], record)
    assert "--cpu-preprocess" in bench_program.child_command(cases[1], record)


def test_the_command_runs_the_turns_and_writes_the_numbers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    record = {**_record(), "import_s": 0.25}
    script = (
        "import json, sys, time\n"
        f"record = {record!r}\n"
        "time.sleep(0.2)\n"
        "now = time.perf_counter()\n"  # the clock of the measurement too
        "record['run'] = [now + at for at in record['run']]\n"
        "for spans in record['stamps'].values():\n"
        "    spans[:] = [[now + a, now + b] for a, b in spans]\n"
        "json.dump(record, open(sys.argv[1], 'w'))\n"
        "print('frames: 4; 22.0 frames a second')\n"
        "time.sleep(0.5)"
    )

    def child(config: str, path: Path, events: bool = True) -> list[str]:
        return [sys.executable, "-c", script, str(path)]

    rows = f"import time; print({GPU_ROW!r}, flush=True); time.sleep(60)"
    monkeypatch.setattr(usage, "GPU_COMMAND", [sys.executable, "-c", rows])
    monkeypatch.setattr(bench_program, "child_command", child)
    monkeypatch.setattr(bench_program, "gpu_state", lambda: {"memory.used": "400"})
    monkeypatch.setattr(
        bench_program, "busy_reasons", lambda limit: ([], {"memory.used": "400"})
    )
    # what else runs on the machine of the test is not its business
    monkeypatch.setattr(usage, "machine_seconds", lambda: 0.0)
    _make_video(tmp_path / "v.mp4")
    arguments = ["--run", "models/dfine_s.yaml", "a.engine", "--warmup", "1"]
    arguments += ["--video", str(tmp_path / "v.mp4"), "--save-video", "on"]
    arguments += ["--rounds", "2", "--output", str(tmp_path / "out.json")]

    bench_program.main(arguments)

    report = json.loads((tmp_path / "out.json").read_text())
    assert report["videos"]["v.mp4"]["frames"] == FRAMES
    one = report["cases"]["a v written"]
    assert one["summary"]["rounds_used"] == 2
    assert one["summary"]["throughput_fps"]["median"] == pytest.approx(100)
    assert one["summary"]["program_fps"]["median"] == 22
    assert one["summary"]["load_s"]["median"] == pytest.approx(0.75)
    assert one["rounds"][0]["result"]["stamps_ms"]["decode"][0] == [1000, 1002]
    # the tracks of the first frame were done 1.019 s after the command waited for
    # 0.2 s, and Python took a moment to start
    assert 1.219 < one["summary"]["first_frame_s"]["median"] < 11
    assert "throughput, frames a second: 100.0" in capsys.readouterr().out


def test_a_live_run_holds_every_frame_back_until_it_is_due(measured: Any) -> None:
    record = measured(real_time=True)

    stamps = record["stamps"]
    due = [start for start, _ in stamps["due"]]
    assert np.diff(due) == pytest.approx([1 / 30] * (FRAMES - 1))
    assert len(stamps["pace"]) == len(stamps["read"]) == FRAMES
    started = [start for start, _ in stamps["preprocess"]]
    assert all(at >= moment for at, moment in zip(started, due, strict=True))
    result = bench_program.analyze(record, warmup=1)
    assert "pace" in result["stages"]


def test_the_latency_of_the_slowest_frames_is_told_apart() -> None:
    record = _record()
    record["stamps"]["encode"][-1][1] += 0.1  # the last frame takes 100 ms more

    latency = bench_program.analyze(record, warmup=1)["latency"]

    assert latency == pytest.approx({"p50": 25, "p95": 115, "p99": 123})


def test_no_events_are_queued_beside_the_cpp_program(tmp_path: Path) -> None:
    alone = ["--run", "m.yaml", "a.engine", "--video", "v.mp4"]
    beside = _cpp_arguments(tmp_path)

    plans = [
        bench_program.make_plan(bench_program._arguments(given))
        for given in (alone, [*alone, "--no-events"], beside)
    ]

    assert [plan.events for plan in plans] == [True, False, False]


def _live_record() -> dict[str, Any]:
    """`_record`, with frames that were due 4 ms before they were decoded."""
    record = _record()
    due = [1 + (10 * n - 4) / 1000 for n in range(4)]
    record["stamps"]["due"] = [[moment, moment] for moment in due]
    record["stamps"]["pace"] = [[moment - 0.001, moment] for moment in due]
    return record


def test_a_frame_of_a_live_source_is_timed_from_when_it_is_due() -> None:
    result = bench_program.analyze(_live_record(), warmup=1)

    # 2 ms of decoding, and 25 + 4 ms from the due moment to the end of the frame
    assert result["latency"]["p50"] == pytest.approx(31)
    assert result["stages"]["to_tracks"]["p50"] == pytest.approx(23)  # 19 + 4
    assert result["stages"]["pace"]["p50"] == pytest.approx(1)


def test_a_live_record_needs_the_moment_of_every_frame() -> None:
    record = _live_record()
    record["stamps"]["due"].pop()

    with pytest.raises(SystemExit, match="due was seen 3 times"):
        bench_program.analyze(record, warmup=1)


def _cpp_arguments(tmp_path: Path, *more: str) -> list[str]:
    (tmp_path / "inference").touch()
    return [
        *["--run", "models/dfine_s.yaml", "a.engine", "--video", "v.mp4"],
        *["--cpp", str(tmp_path / "inference"), *more],
    ]


def test_every_case_takes_turns_with_the_cpp_program(tmp_path: Path) -> None:
    given = _cpp_arguments(tmp_path, "--save-video", "on", "--compare-no-overlap")

    cases = bench_program.make_cases(bench_program._arguments(given), tmp_path)

    program = str(tmp_path / "inference")
    assert [(case.name, case.program, case.overlap) for case in cases] == [
        ("a v written", None, True),
        ("a v written, no overlap", None, False),
        ("a v written, C++", program, True),
        ("a v written, C++, no overlap", program, False),
    ]
    record = tmp_path / "r.json"
    command = bench_program.child_command(cases[2], record, events=False)
    assert command == [
        *[program, "--infer_cfg", cases[0].config],
        *["--record", str(record)],
    ]
    assert bench_program.child_command(cases[3], record)[-1] == "--no-overlap"
    assert bench_program.plain_command(cases[2]) == command[:3]
    assert bench_program.plain_command(cases[0])[1].endswith("inference.py")


def test_a_live_case_has_no_overlap_in_either_program(tmp_path: Path) -> None:
    given = _cpp_arguments(tmp_path, "--save-video", "off", "--real-time")

    cases = bench_program.make_cases(bench_program._arguments(given), tmp_path)

    assert [(case.real_time, case.overlap) for case in cases] == [(True, False)] * 2
    record = tmp_path / "r.json"
    for case in cases:
        command = bench_program.child_command(case, record)
        assert command[-2:] == ["--no-overlap", "--real-time"]


@pytest.mark.parametrize(
    "more, message",
    [
        (["--real-time", "--cost"], "has no --real-time"),
        (["--real-time", "--compare-no-overlap"], "no overlap to compare with"),
        (["--cpp", "nowhere"], "there is no program nowhere"),
    ],
)
def test_options_that_do_not_go_together_stop_the_measurement(
    capsys: pytest.CaptureFixture[str], more: list[str], message: str
) -> None:
    given = ["--run", "m.yaml", "a.engine", "--video", "v.mp4", *more]

    with pytest.raises(SystemExit):
        bench_program._arguments(given)

    assert message in capsys.readouterr().err


def test_the_cost_is_measured_for_each_program(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    given = _cpp_arguments(tmp_path, "--cost")
    cases = bench_program.make_cases(bench_program._arguments(given), tmp_path)
    turns: list[tuple[str | None, str]] = []

    def turn(case: Any, plan: Any, folder: Path, variant: str) -> dict[str, Any]:
        turns.append((case.program, variant))
        return {"program_fps": 1.0, "process_s": 1.0, "disturbed": []}

    monkeypatch.setattr(bench_program, "cost_turn", turn)

    costs = bench_program._costs(cases, bench_program.Plan(1, 1), tmp_path)

    program = str(tmp_path / "inference")
    assert costs["cost"]["case"] == "a v written"
    assert costs["cost_cpp"]["case"] == "a v written, C++"
    assert turns == [(None, one) for one in bench_program.VARIANTS] + [
        (program, one) for one in bench_program.CPP_VARIANTS
    ]


@pytest.mark.gpu
def test_an_engine_that_is_marked_gives_what_the_engine_gives(tmp_path: Path) -> None:
    pytest.importorskip("tensorrt")
    pytest.importorskip("onnxruntime")
    from tests import test_trt_engine as trt  # builds a small model and its engine

    path = str(tmp_path / "small.engine")
    trt.build_engine.build_engine(trt._small_model(tmp_path / "small.onnx"), path)
    recorder = bench_program.Recorder()
    marked_class = bench_program.timed_engine(
        trt.TrtEngine, recorder, bench_program.CudaMarks
    )
    plain, marked = trt.TrtEngine(path), marked_class(path)
    images = np.arange(48, dtype=np.float32).reshape(trt.SHAPE)

    for expected, found in zip(plain(images), marked(images), strict=True):
        np.testing.assert_array_equal(expected, found)

    (split,) = recorder.split
    assert len(split) == 3 and min(split) >= 0
    assert len(recorder.stamps["submit"]) == len(recorder.stamps["wait"]) == 1


@pytest.mark.gpu
def test_an_input_made_on_the_gpu_is_timed_on_the_stream_of_the_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("tensorrt")
    pytest.importorskip("onnxruntime")
    from motkit.detection import cuda_preprocess
    from tests import test_trt_engine as trt  # builds a small model and its engine

    path = str(tmp_path / "small.engine")
    trt.build_engine.build_engine(trt._small_model(tmp_path / "small.onnx"), path)
    recorder = bench_program.Recorder()
    marks = bench_program.CudaMarks()
    engine_class = bench_program.timed_engine(trt.TrtEngine, recorder, lambda: marks)
    preprocessor = bench_program.timed_preprocessor(
        cuda_preprocess.CudaPreprocessor, lambda: marks
    )
    monkeypatch.setattr(cuda_preprocess, "CudaPreprocessor", preprocessor)
    detector_class = bench_program.timed_detector(
        CudaDetector, recorder, lambda: marks, True
    )
    model = ModelSpec(("a",) * 4, 2, 8, "stretch", None, "bgr", 1, None, "pil")
    detector = detector_class(model, engine_class(path), 0.4)
    image = np.random.default_rng(0).integers(0, 256, (6, 24, 3), np.uint8)
    expected = trt.TrtEngine(path)(preprocess(image, model)[0])

    for _ in range(3):  # step by step, then from the graph twice
        found = detector._run_model(image)[:2]
        for one, other in zip(expected, found, strict=True):
            np.testing.assert_array_equal(one, other)

    assert [len(split) for split in recorder.split] == [4, 1, 1]
    assert min(map(min, recorder.split)) >= 0
    assert recorder.graphed == [False, True, True]
    for stage in ("preprocess", "submit", "wait"):
        assert len(recorder.stamps[stage]) == 3
