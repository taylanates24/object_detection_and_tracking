"""`scripts/bench_detector.py`: what it counts, with an engine that is not one."""

import functools
import json
import sys
import time
import types
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from motkit.detection.model import ModelSpec
from scripts import bench_detector

MODEL = ModelSpec(("car",), 32, 64, "letterbox", 114, "bgr", 1, 0.65, "cv2")
NO_NMS = MODEL._replace(nms_iou=None)
CLOCK_ROW = "2505, 11201, 250.5, 60, 0x0000000000000000, P2"


@pytest.fixture(autouse=True)
def _a_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Write one row in place of nvidia-smi, which CI does not have."""
    script = f"import time; print({CLOCK_ROW!r}, flush=True); time.sleep(60)"
    monkeypatch.setattr(bench_detector, "CLOCK_COMMAND", [sys.executable, "-c", script])


class Engine:
    """Finds one car, and remembers that it was run."""

    def __init__(self, name: str, ran: list[str]) -> None:
        self.name, self.ran = name, ran

    def __call__(self, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.ran.append(self.name)
        return (
            np.array([[[1, 1, 9, 9]]], np.float32),
            np.array([[[0.9]]], np.float32),
        )


class StagedEngine(Engine):
    """An `Engine` that can also run without the copies."""

    def send(self, images: np.ndarray) -> None:
        self.ran.append("send")

    def submit(self) -> None:
        self.ran.append("submit")

    def wait(self) -> None:
        self.ran.append("wait")

    def read(self) -> tuple[np.ndarray, np.ndarray]:
        self.ran.append("read")
        return (
            np.array([[[1, 1, 9, 9]]], np.float32),
            np.array([[[0.9]]], np.float32),
        )


def _picture() -> np.ndarray:
    return cv2.imencode(".jpg", np.zeros((48, 96, 3), np.uint8))[1]


def test_percentiles_are_of_each_stage_and_of_the_whole_frame() -> None:
    times = np.array([[1, 2, 3, 4], [2, 3, 4, 5], [9, 9, 9, 9]], float)

    summary = bench_detector.summarize(times)

    assert summary["decode"] == pytest.approx({"p50": 2, "p95": 8.3})
    # the frames took 10, 14 and 36 ms
    assert summary["total"] == pytest.approx({"p50": 14, "p95": 33.8})


def test_rounds_are_joined_by_their_median() -> None:
    def one(total: float, rate: float) -> dict:
        stages = {"total": {"p50": total, "p95": total + 1}}
        return {"stages": stages, "frames_per_second": rate}

    joined = bench_detector.combine([one(10, 100), one(11, 90), one(14, 70)])

    assert joined["stages"]["total"] == {"p50": 11, "p95": 12}
    assert joined["frames_per_second"] == 90
    assert joined["spread"] == pytest.approx(4 / 11)


def test_the_engines_take_turns_and_warm_up_before_each_one() -> None:
    ran: list[str] = []
    runs = [bench_detector.Run(name, MODEL, f"{name}.engine") for name in ("a", "b")]

    def load(path: str) -> Engine:
        ran.append("load " + path)
        return Engine(path.removesuffix(".engine"), ran)

    plan = bench_detector.Plan(warmup=2, rounds=2, score_thr=0.4)

    results = bench_detector.measure(runs, [_picture()] * 5, plan, load)

    # 2 frames of warm-up, 3 timed ones and the 3 again for the frames a second
    a_turn, b_turn = (["load a.engine"] + ["a"] * 8, ["load b.engine"] + ["b"] * 8)
    assert ran == (a_turn + b_turn) * 2
    assert list(results) == ["a", "b"]
    assert len(results["a"]["rounds"]) == 2
    assert results["a"]["stages"].keys() == {*bench_detector.STAGES, "total"}
    assert results["a"]["frames_per_second"] > 0


def test_a_picture_that_cannot_be_decoded_stops() -> None:
    run = bench_detector.Run("a", MODEL, "a.engine")
    broken = np.frombuffer(b"not a picture", np.uint8)

    plan = bench_detector.Plan(warmup=0, rounds=1, score_thr=0.4)

    with pytest.raises(SystemExit, match="cannot be decoded"):
        bench_detector.turn(run, Engine("a", []), [broken], plan)


def test_the_pictures_of_a_label_file_come_in_its_order(tmp_path: Path) -> None:
    for name in ("a.jpg", "b.jpg"):
        (tmp_path / name).write_bytes(b"")
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps({"images": [{"file_name": "b.jpg"}]}))

    assert bench_detector.image_paths(tmp_path, labels) == [tmp_path / "b.jpg"]
    assert [path.name for path in bench_detector.image_paths(tmp_path, None)] == [
        "a.jpg",
        "b.jpg",
        "labels.json",
    ]


def test_it_does_not_start_while_the_gpu_is_in_use() -> None:
    bench_detector.check_free({"memory.used": "0"})

    with pytest.raises(SystemExit, match="4000 MiB"):
        bench_detector.check_free({"memory.used": "4000"})


def _command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, engine: Engine) -> list:
    """Stand in for the GPU; return the arguments that name a model and pictures."""
    stubs = {
        "tensorrt": types.SimpleNamespace(__version__="0.0"),
        "motkit.detection.trt_engine": types.SimpleNamespace(
            TrtEngine=lambda path: engine
        ),
    }
    for name, stub in stubs.items():
        monkeypatch.setitem(sys.modules, name, stub)
    monkeypatch.setattr(bench_detector, "gpu_state", lambda: {"memory.used": "0"})
    pictures = tmp_path / "pictures"
    pictures.mkdir()
    (pictures / "one.jpg").write_bytes(_picture().tobytes())
    model = tmp_path / "model.yaml"
    values = dict(classes=["car"], height=32, width=64, resize="stretch")
    values.update(pad_value=None, channels="bgr", divide_by=1, nms_iou=None)
    values.update(resampling="cv2")
    model.write_text(yaml.safe_dump(values))
    return ["--run", str(model), "a.engine", "--images", str(pictures)]


def test_the_command_writes_what_it_measured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    ran: list[str] = []
    arguments = _command(tmp_path, monkeypatch, Engine("a", ran))
    output = tmp_path / "result.json"

    bench_detector.main(
        arguments
        + ["--warmup", "1", "--frames", "2", "--rounds", "1", "--output", str(output)]
    )

    report = json.loads(output.read_text())
    assert report["pictures"] == 1 and report["frames"] == 2
    assert list(report["results"]) == ["a"]
    assert len(ran) == 1 + 2 + 2  # one picture is used again for every frame
    assert "p50 / p95, milliseconds a frame" in capsys.readouterr().out


def _model_only(model: ModelSpec, rounds: int) -> tuple[list[str], dict[str, dict]]:
    """Measure one fake engine without the copies; return what it was asked to do."""
    ran: list[str] = []
    plan = bench_detector.Plan(2, rounds, 0.4, nms_pictures=2)
    take = functools.partial(bench_detector.model_turn, outputs={})
    results = bench_detector.measure(
        [bench_detector.Run("a", model, "a.engine")],
        [_picture()] * 5,
        plan,
        lambda path: StagedEngine("call", ran),
        take,
    )
    return ran, results


def test_the_model_alone_is_run_back_to_back_and_then_checked() -> None:
    ran, results = _model_only(MODEL, rounds=2)

    # the input once; 2 frames of warm-up and 3 timed ones; then what the last run
    # left behind is compared with a call
    timed = ["send"] + ["submit", "wait"] * 5 + ["read", "call"]
    # the outputs of the 2 pictures of the suppression are made in the first round
    assert ran == timed + ["call"] * 2 + timed
    stages = results["a"]["stages"]
    assert list(stages) == ["submit", "wait", "engine", "nms", "total"]
    assert len(results["a"]["rounds"][0]["frames_ms"]["engine"]) == 3
    assert len(results["a"]["rounds"][0]["frames_ms"]["nms"]) == 3
    assert results["a"]["engine_frames_per_second"] > 0


def test_a_model_without_suppression_has_no_time_for_it() -> None:
    ran, results = _model_only(NO_NMS, rounds=1)

    assert ran.count("call") == 1  # only the check
    stages = results["a"]["stages"]
    assert list(stages) == ["submit", "wait", "engine", "total"]
    assert stages["total"] == stages["engine"]


def test_a_frame_of_the_model_alone_is_its_run_and_its_suppression() -> None:
    run_ms = np.array([[1, 2], [1, 3], [1, 8]], float)

    summary = bench_detector.summarize_model(run_ms, np.array([1, 1, 5], float))

    assert summary["stages"]["engine"]["p50"] == 4
    assert summary["stages"]["nms"]["p50"] == 1
    # the frames took 4, 5 and 14 ms
    assert summary["stages"]["total"]["p50"] == 5
    assert summary["engine_frames_per_second"] == pytest.approx(3000 / 16)
    assert summary["frames_per_second"] == pytest.approx(3000 / 23)


def test_a_run_that_does_not_give_what_a_call_gives_stops() -> None:
    class Stale(StagedEngine):
        def read(self) -> tuple[np.ndarray, np.ndarray]:
            boxes, scores = super().read()
            return boxes + 1, scores

    plan = bench_detector.Plan(0, 1, 0.4)
    run = bench_detector.Run("a", NO_NMS, "a.engine")

    with pytest.raises(SystemExit, match="not give what a call gives"):
        bench_detector.model_turn(run, Stale("a", []), [_picture()], plan, {})


def test_the_spread_of_every_stage_is_kept() -> None:
    def one(engine: float, total: float) -> dict:
        stages = {
            "engine": {"p50": engine, "p95": engine},
            "total": {"p50": total, "p95": total},
        }
        return {"stages": stages, "frames_per_second": 1}

    joined = bench_detector.combine([one(4, 10), one(5, 10), one(4, 10)])

    assert joined["spreads"] == pytest.approx({"engine": 0.25, "total": 0})


def test_the_clock_of_the_marked_part_is_summed_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    go = tmp_path / "go"
    script = f"""
import pathlib, time
print("210, 405, 20.0, 40, 0x0000000000000001, P8", flush=True)
while not pathlib.Path({str(go)!r}).exists():
    time.sleep(0.01)
for clock in (2700, 2505, 2600):
    print(f"{{clock}}, 11201, 250.5, 60, 0x0000000000000004, P2", flush=True)
time.sleep(60)
"""
    monkeypatch.setattr(bench_detector, "CLOCK_COMMAND", [sys.executable, "-c", script])

    with bench_detector.ClockWatch() as clock:
        _until(lambda: clock.rows() == 1)
        clock.mark()
        go.write_text("")
        _until(lambda: clock.rows() == 4)

    assert clock.summary["samples"] == 3  # the one before the mark is left out
    assert clock.summary["sm_mhz"] == {"min": 2505, "median": 2600, "max": 2700}
    assert clock.summary["power_w"]["median"] == 250.5
    assert clock.summary["throttle"] == ["0x0000000000000004"]
    assert clock.summary["pstate"] == ["P2"]


def _until(done: Callable[[], bool]) -> None:
    for _ in range(1000):
        if done():
            return
        time.sleep(0.01)
    pytest.fail("the clock was not read")


def test_the_command_measures_the_model_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    ran: list[str] = []
    arguments = _command(tmp_path, monkeypatch, StagedEngine("call", ran))
    output = tmp_path / "result.json"

    bench_detector.main(
        arguments
        + ["--model-only", "--nms-pictures", "1", "--warmup", "1", "--frames", "2"]
        + ["--rounds", "1", "--output", str(output)]
    )

    report = json.loads(output.read_text())
    assert report["model_only"] and report["nms_pictures"] == 1
    assert report["results"]["a"]["stages"].keys() >= {"engine", "total"}
    assert ran.count("submit") == 3
    printed = capsys.readouterr().out
    assert "the model alone" in printed and "by the engine alone" in printed
