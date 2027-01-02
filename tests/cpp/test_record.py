"""The times that the C++ program writes, as `scripts/bench_program.py` reads them.

The program is `fake_program` of `test_program.py`: the C++ program with a GPU that is
not there.
"""

import json
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest

from motkit import program
from scripts import bench_program
from tests.cpp.test_program import (
    FRAMES,
    Detector,
    Source,
    _bytes_of,
    _make_video,
    _scripted,
    _write_config,
)
from tests.cpp.tools import tool

PROGRAM_STAGES = {*bench_program.STAGES, *bench_program.HANDOVERS, "load", "close"}


@pytest.fixture(autouse=True)
def _built() -> None:
    tool("fake_program")


def _run(folder: Path, config: str, *options: str) -> subprocess.CompletedProcess:
    command = [tool("fake_program"), "nothing", "0", "--infer_cfg", config, *options]
    data = _bytes_of(_scripted(number) for number in range(FRAMES))
    return subprocess.run(
        command, input=data, capture_output=True, cwd=folder, timeout=120
    )


def _record(folder: Path, *options: str, save: bool = True) -> dict[str, Any]:
    """Run the program on a video of the folder and return what it noted."""
    output = str(folder / "noted.mp4")
    config = _write_config(folder, output, save_video=save)
    done = _run(folder, config, "--record", "times.json", *options)
    assert done.returncode == 0, done.stderr.decode()
    record: dict[str, Any] = json.loads((folder / "times.json").read_text())
    return record


def test_the_stages_are_those_of_the_python_program(tmp_path: Path) -> None:
    _make_video(tmp_path / "in.mp4", Source())
    before = time.perf_counter()

    record = _record(tmp_path)

    after = time.perf_counter()
    stamps = record["stamps"]
    assert set(stamps) == PROGRAM_STAGES
    once = {"load", "close"}
    assert {len(stamps[name]) for name in PROGRAM_STAGES - once} == {FRAMES}
    assert [len(stamps[name]) for name in once] == [1, 1]
    # the clock of the program is that of `time.perf_counter`
    times = [at for spans in stamps.values() for span in spans for at in span]
    assert before < record["run"][0] <= min(times)
    assert max(times) <= record["run"][1] < after
    assert all(start <= end for spans in stamps.values() for start, end in spans)
    # the first picture of a size is not run in one piece
    assert record["graphed"] == [False] + [True] * (FRAMES - 1)
    assert record["batches"] == [1] * FRAMES


def test_the_tracks_are_counted_as_in_python(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_video(tmp_path / "in.mp4", Source())
    monkeypatch.setattr(program, "load_detector", lambda section: Detector())
    config = _write_config(tmp_path, str(tmp_path / "python.mp4"))
    python = bench_program.run_program(config, bench_program.Recorder())

    record = _record(tmp_path)

    assert record["tracks"] == python["tracks"]
    assert max(record["tracks"]) > 1


def test_the_benchmark_sums_up_what_the_program_noted(tmp_path: Path) -> None:
    _make_video(tmp_path / "in.mp4", Source())
    record = _record(tmp_path)

    result = bench_program.analyze(record, warmup=2)

    bench_program.check_graph(record, True, 2)
    bench_program.check_overlap(record, True, 2)
    assert result["frames"] == FRAMES - 2
    assert set(bench_program.STAGES) <= set(result["stages"])
    assert result["latency"]["p50"] > 0 and result["load_s"] >= 0


def test_the_stages_of_a_run_are_noted_once_for_its_frames(tmp_path: Path) -> None:
    _make_video(tmp_path / "in.mp4", Source())  # 40 frames
    config = _write_config(tmp_path, str(tmp_path / "noted.mp4"))
    command = [tool("fake_program"), "nothing", "0", "--batch", "3"]
    command += ["--infer_cfg", config, "--record", "times.json"]
    data = _bytes_of(_scripted(number) for number in range(FRAMES))

    done = subprocess.run(
        command, input=data, capture_output=True, cwd=tmp_path, timeout=120
    )

    assert done.returncode == 0, done.stderr.decode()
    record = json.loads((tmp_path / "times.json").read_text())
    assert record["batches"] == [3] * 13 + [1]
    assert record["graphed"] == [False] + [True] * 13
    stamps = record["stamps"]
    assert {len(stamps[name]) for name in ("preprocess", "submit", "wait")} == {14}
    assert {len(stamps[name]) for name in ("decode", "postprocess", "tracker")} == {40}
    bench_program.check_graph(record, True, 3)
    bench_program.check_overlap(record, True, 3)
    result = bench_program.analyze(record, warmup=3)
    assert result["frames"] == FRAMES - 3


def test_noting_the_times_changes_nothing_that_is_written(tmp_path: Path) -> None:
    _make_video(tmp_path / "in.mp4", Source())
    plain = _run(tmp_path, _write_config(tmp_path, str(tmp_path / "plain.mp4")))
    assert plain.returncode == 0, plain.stderr.decode()

    for options in ((), ("--no-overlap",), ("--real-time", "--no-overlap")):
        _record(tmp_path, *options)

        written = (tmp_path / "noted.mp4").read_bytes()
        assert written == (tmp_path / "plain.mp4").read_bytes(), options


def test_without_overlap_a_frame_is_done_before_the_next_starts(
    tmp_path: Path,
) -> None:
    _make_video(tmp_path / "in.mp4", Source())

    record = _record(tmp_path, "--no-overlap")

    bench_program.check_overlap(record, False, 2)
    stamps = record["stamps"]
    done = [end for _, end in stamps["write"][:-1]]
    started = [start for start, _ in stamps["preprocess"][1:]]
    assert all(one <= other for one, other in zip(done, started, strict=True))


def test_a_live_run_holds_every_frame_back_until_it_is_due(tmp_path: Path) -> None:
    _make_video(tmp_path / "in.mp4", Source(fps=50))

    record = _record(tmp_path, "--real-time", "--no-overlap")

    stamps = record["stamps"]
    due = [start for start, _ in stamps["due"]]
    assert [b - a for a, b in zip(due, due[1:], strict=False)] == pytest.approx(
        [1 / 50] * (FRAMES - 1), abs=1e-6
    )
    released = [end for _, end in stamps["pace"]]
    assert all(at >= moment for at, moment in zip(released, due, strict=True))
    assert record["run"][1] - record["run"][0] > (FRAMES - 1) / 50
    bench_program.analyze(record, warmup=2)


def test_without_an_output_video_nothing_is_encoded(tmp_path: Path) -> None:
    _make_video(tmp_path / "in.mp4", Source())

    record = _record(tmp_path, save=False)

    assert set(record["stamps"]) == PROGRAM_STAGES - {"encode"}
    bench_program.analyze(record, warmup=2)


def test_times_that_cannot_be_written_are_an_error(tmp_path: Path) -> None:
    _make_video(tmp_path / "in.mp4", Source())
    config = _write_config(tmp_path, str(tmp_path / "out.mp4"))

    done = _run(tmp_path, config, "--record", "nowhere/times.json")

    assert done.returncode == 1
    assert b"nowhere/times.json: the times cannot be written here." in done.stderr
