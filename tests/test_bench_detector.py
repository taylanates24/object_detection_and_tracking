"""`scripts/bench_detector.py`: what it counts, with an engine that is not one."""

import json
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from detection.model import ModelSpec
from scripts import bench_detector

MODEL = ModelSpec(("car",), 32, 64, "letterbox", 114, "bgr", 1, 0.65, "cv2")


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


def test_the_command_writes_what_it_measured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    ran: list[str] = []
    stubs = {
        "tensorrt": types.SimpleNamespace(__version__="0.0"),
        "detection.trt_engine": types.SimpleNamespace(
            TrtEngine=lambda path: Engine("a", ran)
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
    output = tmp_path / "result.json"

    bench_detector.main(
        ["--run", str(model), "a.engine", "--images", str(pictures)]
        + ["--warmup", "1", "--frames", "2", "--rounds", "1", "--output", str(output)]
    )

    report = json.loads(output.read_text())
    assert report["pictures"] == 1 and report["frames"] == 2
    assert list(report["results"]) == ["a"]
    assert len(ran) == 1 + 2 + 2  # one picture is used again for every frame
    assert "p50 / p95, milliseconds a frame" in capsys.readouterr().out
