"""The C++ program against `inference.py` on real video files.

Neither has a model: both get the same raw outputs of one, run after run, and do the
rest themselves. The C++ program gets them through `fake_program`, the Python program
through a detector here. The output videos have to be the same byte by byte, and so
have the messages.
"""

import logging
import os
import subprocess
from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
import pytest
import yaml

from motkit import program
from motkit.config import read_config
from motkit.detection.postprocess import Selection, postprocess
from motkit.detection.preprocess import Scale
from motkit.tracking import Detections
from tests.cpp.tools import tool

CLASSES = ("pedestrian", "rider", "car")
INPUT = (64, 32)  # width, height of the model
SCORE_THR = 0.4
FRAMES = 40

Output = tuple[np.ndarray, np.ndarray]  # boxes (n, 4) and scores (n, classes)


class Source(NamedTuple):
    """The input video of a test."""

    frames: int = FRAMES
    size: tuple[int, int] = (320, 240)  # width, height
    fps: float = 30


@pytest.fixture(autouse=True)
def _built() -> None:
    """Skip before the Python program runs, if there is nothing to compare it with."""
    tool("fake_program")


def _make_video(path: Path, source: Source) -> None:
    code = cv2.VideoWriter.fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), code, source.fps, source.size)
    width, height = source.size
    across, down = np.meshgrid(np.arange(width), np.arange(height))
    for number in range(source.frames):
        frame = np.stack((across + 3 * number, down, across + down), 2) % 256
        frame = frame.astype(np.uint8)
        cv2.circle(frame, (7 * number % width, height // 2), 20, (255, 255, 255), -1)
        writer.write(frame)
    writer.release()


def _scripted(number: int) -> Output:
    """What the model gives at its run with this number.

    Two cars cross, a rider is gone for a while, one box has a score under the
    threshold and another one is not a number on some runs.
    """
    boxes = [
        [2 + 0.5 * number, 4, 14 + 0.5 * number, 15],
        [40 - 0.5 * number, 5.25, 52 - 0.5 * number, 16.5],
        [20, 18, 26.3, 30.7],
        [50, 20, 60, 30],
    ]
    scores = np.zeros((len(boxes), len(CLASSES)), np.float32)
    scores[0, 2] = 0.9
    scores[1, 2] = 0.8 - 0.005 * number
    scores[2, 1] = 0.1 if 8 <= number % 20 < 14 else 0.75
    scores[3, 0] = 0.2
    if number % 11 == 5:
        boxes.append([np.nan] * 4)
        scores = np.concatenate((scores, [[0.95, 0, 0]])).astype(np.float32)
    return np.array(boxes, np.float32), scores


def _bytes_of(outputs: Iterable[Output]) -> bytes:
    """The outputs as `fake_program` reads them."""
    return b"".join(
        np.int32(len(boxes)).tobytes() + boxes.tobytes() + scores.tobytes()
        for boxes, scores in outputs
    )


class Detector:
    """The Python detector of the same outputs; it fails at the run `fails_at`."""

    class_names = CLASSES

    def __init__(self, fails_at: int | None = None) -> None:
        self.fails_at, self.runs = fails_at, 0

    def detect(self, image: np.ndarray) -> Detections:
        if self.runs == self.fails_at:
            raise RuntimeError("the model failed")
        height, width = image.shape[:2]
        scale = Scale(INPUT[0] / width, INPUT[1] / height)
        boxes, scores = _scripted(self.runs)
        self.runs += 1
        return postprocess(boxes, scores, scale, Selection(SCORE_THR, None))


def _write_config(
    folder: Path, output: str, tracker: str = "", **values: object
) -> str:
    """Write a config file for the video `in.mp4` of the folder; return its path."""
    model = folder / "model.yaml"
    model.write_text(
        yaml.safe_dump(
            dict(classes=list(CLASSES), height=INPUT[1], width=INPUT[0])
            | dict(resize="stretch", pad_value=None, channels="rgb", divide_by=1)
            | dict(nms_iou=None, resampling="pil")
        )
    )
    detector = dict(model=str(model), engine="none.engine", score_thr=SCORE_THR)
    content = dict(
        detector=detector,
        input_video=str(folder / "in.mp4"),
        save_video=True,
        save_video_path=output,
    )
    content.update(values)
    path = folder / f"{Path(output).stem}.yaml"
    path.write_text(f"tracker: {{{tracker}}}\n" + yaml.safe_dump(content))
    return str(path)


def _cpp(
    folder: Path,
    config: str,
    fails: tuple[str, int] = ("nothing", 0),  # what happens, and at which run
    pictures: int = FRAMES,
    batch: int = 1,
) -> subprocess.CompletedProcess:
    command = [tool("fake_program"), fails[0], str(fails[1]), "--batch", str(batch)]
    command += ["--infer_cfg", config]
    data = _bytes_of(_scripted(number) for number in range(pictures))
    return subprocess.run(
        command, input=data, capture_output=True, cwd=folder, timeout=120
    )


def _python(config: str, fails_at: int | None = None) -> None:
    detector = Detector(fails_at)
    program.run(read_config(config), lambda section: detector)


def _frames(path: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    frames = []
    while True:
        found, frame = capture.read()
        if not found:
            capture.release()
            return frames
        frames.append(frame)


def _log_lines(done: subprocess.CompletedProcess) -> list[str]:
    """The lines of the program, without those of the libraries."""
    lines = done.stderr.decode().splitlines()
    return [line for line in lines if line.startswith(("INFO:", "WARNING:"))]


def _without_speed(line: str) -> str:
    return line.split(";")[0] if line.startswith("INFO: frames") else line


def _batch_note(batch: int) -> list[str]:
    """What the C++ program alone says, of a batch of more than one picture."""
    if batch == 1:
        return []
    return [
        f"INFO: the engine takes {batch} frames at once; a frame of a live source "
        f"waits for up to {batch - 1} more"
    ]


def _same_run(
    folder: Path,
    caplog: pytest.LogCaptureFixture,
    tracker: str = "",
    batch: int = 1,
) -> None:
    """Fail unless both programs write the same video and say the same."""
    caplog.set_level(logging.INFO)
    caplog.clear()
    _python(_write_config(folder, str(folder / "python.mp4"), tracker))
    said = [f"{r.levelname}: {r.getMessage()}" for r in caplog.records]

    config = _write_config(folder, str(folder / "cpp.mp4"), tracker)
    done = _cpp(folder, config, batch=batch)

    assert done.returncode == 0, done.stderr.decode()
    expected, written = _frames(folder / "python.mp4"), _frames(folder / "cpp.mp4")
    assert len(written) == len(expected) > 0
    for number, (one, other) in enumerate(zip(written, expected, strict=True)):
        np.testing.assert_array_equal(one, other, err_msg=f"frame {number}")
    assert (folder / "cpp.mp4").read_bytes() == (folder / "python.mp4").read_bytes()
    assert [_without_speed(line) for line in _log_lines(done)] == [
        *_batch_note(batch),
        *(_without_speed(line) for line in said),
    ]


@pytest.mark.parametrize(
    "tracker",
    [
        "",
        "skip_frame: 1",
        "skip_frame: 4",
        "min_hits: 4, max_age: 0.1, keep_lost: 1.0",
        "iou_threshold: 0.7, keep_lost: 0",
    ],
)
def test_the_output_video_is_that_of_python(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, tracker: str
) -> None:
    _make_video(tmp_path / "in.mp4", Source())

    _same_run(tmp_path, caplog, tracker)

    drawn = _frames(tmp_path / "cpp.mp4")
    difference = np.abs(drawn[20].astype(int) - _frames(tmp_path / "in.mp4")[20])
    assert difference.max() > 100  # something was drawn


@pytest.mark.parametrize(
    "source",
    [
        Source(frames=1),
        Source(frames=2),
        Source(frames=3),
        Source(size=(64, 32), fps=5),
        Source(size=(1280, 720), fps=29.97),
        Source(size=(322, 182), fps=60),
    ],
)
def test_videos_of_other_lengths_sizes_and_rates(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, source: Source
) -> None:
    _make_video(tmp_path / "in.mp4", source)

    _same_run(tmp_path, caplog)


@pytest.mark.parametrize("batch", [2, 3, 4, 8])
@pytest.mark.parametrize("runs, more", [(0, 1), (1, -1), (1, 0), (1, 1), (5, 0)])
def test_a_batch_writes_the_video_of_python(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    batch: int,
    runs: int,
    more: int,
) -> None:
    """Videos of a full number of runs, and of one frame more and less."""
    _make_video(tmp_path / "in.mp4", Source(frames=runs * batch + more))

    _same_run(tmp_path, caplog, batch=batch)


@pytest.mark.parametrize(
    "tracker", ["min_hits: 4, max_age: 0.1, keep_lost: 1.0", "iou_threshold: 0.7"]
)
def test_a_batch_keeps_the_order_of_the_frames(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, tracker: str
) -> None:
    _make_video(tmp_path / "in.mp4", Source())

    _same_run(tmp_path, caplog, tracker, batch=4)


def test_a_batch_and_skipped_frames_are_refused(tmp_path: Path) -> None:
    _make_video(tmp_path / "in.mp4", Source(frames=3))
    out = tmp_path / "out.mp4"
    out.write_bytes(b"an older video")

    done = _cpp(tmp_path, _write_config(tmp_path, str(out), "skip_frame: 1"), batch=2)

    assert done.returncode == 1
    said = done.stderr.decode().splitlines()[-1]
    assert said.startswith("skip_frame must be 0 with an engine that takes 2 pictures")
    assert out.read_bytes() == b"an older video"


@pytest.mark.parametrize("fails", ["queue", "wait"])
@pytest.mark.parametrize("at", [0, 1, 4])
def test_an_error_of_a_run_loses_the_frames_from_its_first_one_on(
    tmp_path: Path, fails: str, at: int
) -> None:
    batch = 3
    _make_video(tmp_path / "in.mp4", Source(frames=14))  # 4 full runs and 2 frames
    with pytest.raises(RuntimeError, match="the model failed"):
        _python(_write_config(tmp_path, str(tmp_path / "python.mp4")), at * batch)

    config = _write_config(tmp_path, str(tmp_path / "cpp.mp4"))
    done = _cpp(tmp_path, config, (fails, at), batch=batch)

    assert done.returncode == 1
    assert done.stderr.decode().splitlines()[-1] == "the model failed"
    assert len(_frames(tmp_path / "cpp.mp4")) == at * batch
    assert (tmp_path / "cpp.mp4").read_bytes() == (tmp_path / "python.mp4").read_bytes()


def test_ctrl_c_with_a_batch_leaves_the_runs_before_it(tmp_path: Path) -> None:
    _make_video(tmp_path / "in.mp4", Source())
    full = _cpp(tmp_path, _write_config(tmp_path, str(tmp_path / "full.mp4")))
    assert full.returncode == 0, full.stderr.decode()
    config = _write_config(tmp_path, str(tmp_path / "cut.mp4"))

    done = _cpp(tmp_path, config, ("interrupt", 2), batch=4)

    assert done.returncode == 130, done.stderr.decode()
    frames = _frames(tmp_path / "cut.mp4")
    assert len(frames) == 8  # the runs 0 and 1; run 2 was started and is left
    np.testing.assert_array_equal(frames, _frames(tmp_path / "full.mp4")[:8])


def test_a_video_that_ends_too_early_is_warned_about(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Half of an AVI file: its header still says how many frames it had."""
    cut = tmp_path / "in.avi"
    writer = cv2.VideoWriter(str(cut), cv2.VideoWriter.fourcc(*"MJPG"), 30, (128, 64))
    noise = np.random.default_rng(0)
    for _ in range(FRAMES):
        writer.write(noise.integers(0, 255, (64, 128, 3), np.uint8))
    writer.release()
    cut.write_bytes(cut.read_bytes()[: cut.stat().st_size // 2])
    cut.rename(tmp_path / "in.mp4")  # the name in the config; the content is AVI

    _same_run(tmp_path, caplog)

    assert any("of the 40 frames" in r.getMessage() for r in caplog.records)


def test_no_file_is_written_without_save_video(tmp_path: Path) -> None:
    _make_video(tmp_path / "in.mp4", Source())
    out = tmp_path / "out.mp4"

    done = _cpp(tmp_path, _write_config(tmp_path, str(out), save_video=False))

    assert done.returncode == 0, done.stderr.decode()
    assert not out.exists()
    line, dropped = _log_lines(done)
    assert dropped.startswith("WARNING: dropped detections: ")
    assert line.startswith(f"INFO: frames: {FRAMES}; ")
    assert float(line.split()[3]) > 0


@pytest.mark.parametrize("fails", ["queue", "wait"])
@pytest.mark.parametrize("at", [0, 1, 7, FRAMES - 1])
def test_the_video_written_up_to_an_error_is_that_of_python(
    tmp_path: Path, fails: str, at: int
) -> None:
    _make_video(tmp_path / "in.mp4", Source())
    with pytest.raises(RuntimeError, match="the model failed"):
        _python(_write_config(tmp_path, str(tmp_path / "python.mp4")), at)

    done = _cpp(
        tmp_path, _write_config(tmp_path, str(tmp_path / "cpp.mp4")), (fails, at)
    )

    assert done.returncode == 1
    assert done.stderr.decode().splitlines()[-1] == "the model failed"
    assert len(_frames(tmp_path / "cpp.mp4")) == at
    assert (tmp_path / "cpp.mp4").read_bytes() == (tmp_path / "python.mp4").read_bytes()


def test_ctrl_c_leaves_a_video_that_can_be_read(tmp_path: Path) -> None:
    _make_video(tmp_path / "in.mp4", Source())
    full = _cpp(tmp_path, _write_config(tmp_path, str(tmp_path / "full.mp4")))
    assert full.returncode == 0, full.stderr.decode()
    config = _write_config(tmp_path, str(tmp_path / "cut.mp4"))

    done = _cpp(tmp_path, config, ("interrupt", 9))

    assert done.returncode == 130, done.stderr.decode()
    assert done.stderr.decode().splitlines()[-1] == "interrupted"
    frames = _frames(tmp_path / "cut.mp4")
    # at its run 9 the detector starts on frame 9 while frame 8 is not tracked yet;
    # frame 8 is written then, and nothing after it
    assert len(frames) == 9
    np.testing.assert_array_equal(frames, _frames(tmp_path / "full.mp4")[: len(frames)])


def _refused(folder: Path, output: str, **values: object) -> None:
    """Fail unless both programs stop with the same words, before the model."""
    config = _write_config(folder, output, **values)
    loaded: list = []
    with pytest.raises(SystemExit) as stopped:
        program.run(read_config(config), loaded.append)

    # no run has an output: the program would fail, if it got so far as to load
    done = _cpp(folder, config, pictures=0)

    assert loaded == []
    assert done.returncode == 1
    assert done.stderr.decode().splitlines()[-1] == str(stopped.value)


@pytest.mark.parametrize("content", [None, b"not a video"])
def test_an_input_that_cannot_be_opened(tmp_path: Path, content: bytes | None) -> None:
    if content is not None:
        (tmp_path / "in.mp4").write_bytes(content)

    _refused(tmp_path, str(tmp_path / "out.mp4"))


@pytest.mark.parametrize(
    "spelled", ["in.mp4", "link.mp4", "sub/../in.mp4", "results/out.mp4", ".", "sub/"]
)
def test_an_output_that_cannot_be_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spelled: str
) -> None:
    _make_video(tmp_path / "in.mp4", Source(frames=3))
    (tmp_path / "link.mp4").symlink_to("in.mp4")
    (tmp_path / "sub").mkdir()
    monkeypatch.chdir(tmp_path)  # the output is given as a relative path
    before = (tmp_path / "in.mp4").read_bytes()

    _refused(tmp_path, spelled)

    assert (tmp_path / "in.mp4").read_bytes() == before


@pytest.mark.skipif(os.geteuid() == 0, reason="root may write anything")
@pytest.mark.parametrize("closed", ["folder", "out.mp4"])
def test_an_output_without_the_right_to_write(tmp_path: Path, closed: str) -> None:
    _make_video(tmp_path / "in.mp4", Source(frames=3))
    (tmp_path / "folder").mkdir()
    out = tmp_path / closed
    if closed == "folder":
        out.chmod(0o500)
        out = out / "out.mp4"
    else:
        out.write_bytes(b"an older video")
        out.chmod(0o400)

    _refused(tmp_path, str(out))


def test_a_name_without_a_video_format(tmp_path: Path) -> None:
    _make_video(tmp_path / "in.mp4", Source(frames=3))
    out = tmp_path / "notes.txt"
    out.write_bytes(b"notes")
    config = _write_config(tmp_path, str(out))
    with pytest.raises(SystemExit) as stopped:
        _python(config)

    done = _cpp(tmp_path, config)

    assert done.returncode == 1
    assert done.stderr.decode().splitlines()[-1] == str(stopped.value)
    assert out.read_bytes() == b"notes"


def test_a_model_that_does_not_load_leaves_the_old_output(tmp_path: Path) -> None:
    _make_video(tmp_path / "in.mp4", Source(frames=3))
    out = tmp_path / "out.mp4"
    out.write_bytes(b"an older video")
    config = _write_config(tmp_path, str(out))
    model = tmp_path / "model.yaml"
    model.write_text(model.read_text().replace("resampling: pil", "resampling: cv2"))

    done = _cpp(tmp_path, config)

    assert done.returncode == 1
    assert "the C++ program only runs models with" in done.stderr.decode()
    assert out.read_bytes() == b"an older video"


def test_without_nvenc_the_program_stops_and_leaves_the_old_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_video(tmp_path / "in.mp4", Source())
    (tmp_path / "out.mp4").write_bytes(b"an older video")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")  # no GPU for NVENC, here too
    output = str(tmp_path / "out.mp4")

    done = _cpp(tmp_path, _write_config(tmp_path, output, save_video_encoder="nvenc"))

    assert done.returncode == 1, done.stderr.decode()
    assert "out.mp4: NVENC cannot be opened: " in done.stderr.decode()
    assert (tmp_path / "out.mp4").read_bytes() == b"an older video"


@pytest.mark.parametrize(
    "arguments, code",
    [(["--infer_cfg={config}"], 0), (["--config", "{config}"], 2), (["--help"], 2)],
)
def test_the_command_line_names_the_config_file(
    tmp_path: Path, arguments: list[str], code: int
) -> None:
    _make_video(tmp_path / "in.mp4", Source(frames=3))
    config = _write_config(tmp_path, str(tmp_path / "out.mp4"))
    given = [argument.format(config=config) for argument in arguments]

    done = subprocess.run(
        [tool("fake_program"), "nothing", "0", *given],
        input=_bytes_of(_scripted(number) for number in range(3)),
        capture_output=True,
        cwd=tmp_path,
        timeout=60,
    )

    assert done.returncode == code, done.stderr.decode()
