"""Detection files and the run that writes them, with a detector made for the test."""

import json
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest

from evaluation import detect_videos, detection_files
from evaluation.detection_files import (
    digest,
    read_meta,
    read_video,
    write_meta,
    write_video,
)
from motkit.tracking import Detections

VIDEOS = ("a", "b")


def _frame(*rows: tuple[list[float], float, int]) -> Detections:
    return Detections(
        np.array([row[0] for row in rows], dtype=np.float32).reshape(-1, 4),
        np.array([row[1] for row in rows], dtype=np.float32),
        np.array([row[2] for row in rows], dtype=int),
    )


FRAMES = [
    _frame(([1.5, 2, 30, 40], 0.9, 2), ([5, 6, 70, 80], 0.011, 9)),
    _frame(),
    _frame(([0, 0, 10, 10], 0.5, 0)),
]


def _same(first: list[Detections], second: list[Detections]) -> None:
    assert len(first) == len(second)
    for one, other in zip(first, second, strict=True):
        for column, expected in zip(one, other, strict=True):
            np.testing.assert_array_equal(column, expected)


def test_a_video_is_read_back_as_it_was_written(tmp_path: Path) -> None:
    write_video(tmp_path, "a", FRAMES)

    found = read_video(tmp_path, "a")

    _same(found, FRAMES)
    assert found[0].boxes.dtype == np.float32
    assert found[1].boxes.shape == (0, 4)
    assert not list(tmp_path.glob("*.part"))


def test_a_video_without_frames_is_read_back(tmp_path: Path) -> None:
    write_video(tmp_path, "a", [])

    assert read_video(tmp_path, "a") == []


def test_a_label_above_a_byte_is_not_written(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="byte"):
        write_video(tmp_path, "a", [_frame(([0, 0, 1, 1], 0.5, 256))])


def _columns() -> dict[str, np.ndarray]:
    return {
        "boxes": np.zeros((2, 4), np.float32),
        "scores": np.zeros(2, np.float32),
        "labels": np.zeros(2, np.uint8),
        "offsets": np.array([0, 1, 2], np.int32),
    }


@pytest.mark.parametrize(
    "broken",
    [
        {"boxes": np.zeros((3, 4), np.float32)},
        {"boxes": np.zeros((2, 4), np.float64)},
        {"labels": np.zeros(1, np.uint8)},
        {"offsets": np.array([0, 2, 1], np.int32)},
        {"offsets": np.array([1, 2], np.int32)},
        {"offsets": np.array([0, 1], np.int32)},
        {"offsets": np.zeros(0, np.int32)},
        {"extra": np.zeros(1)},
    ],
)
def test_a_file_of_another_shape_stops(tmp_path: Path, broken: dict) -> None:
    np.savez(tmp_path / "a.npz", **{**_columns(), **broken})

    with pytest.raises(SystemExit, match="not a detection file"):
        read_video(tmp_path, "a")


def test_a_cut_off_file_stops(tmp_path: Path) -> None:
    write_video(tmp_path, "a", FRAMES)
    path = tmp_path / "a.npz"
    path.write_bytes(path.read_bytes()[:100])

    with pytest.raises(SystemExit, match="cannot read"):
        read_video(tmp_path, "a")


def test_the_digest_follows_the_detections_and_not_the_file(tmp_path: Path) -> None:
    write_video(tmp_path, "a", FRAMES)
    first = digest(tmp_path, ["a"])

    write_video(tmp_path, "a", FRAMES)
    again = digest(tmp_path, ["a"])
    write_video(tmp_path, "a", [FRAMES[1], FRAMES[0], FRAMES[2]])

    assert first == again != digest(tmp_path, ["a"])


def test_a_folder_keeps_the_detections_of_one_run(tmp_path: Path) -> None:
    write_meta(tmp_path, {"engine": "x", "date": "2026-01-01"})

    write_meta(tmp_path, {"engine": "x", "date": "2026-01-02"})
    with pytest.raises(SystemExit, match="engine differ"):
        write_meta(tmp_path, {"engine": "y", "date": "2026-01-02"})

    assert read_meta(tmp_path) == {"engine": "x", "date": "2026-01-01"}


def test_a_folder_without_meta_is_not_one_of_detections(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="meta.json"):
        read_meta(tmp_path)


def _data(tmp_path: Path, split: str = "train", frames: int = 3) -> list[str]:
    """Write small frames and labels of two videos; return the arguments for them."""
    images, labels = tmp_path / "images", tmp_path / "labels" / split
    labels.mkdir(parents=True)
    for video, name in enumerate(VIDEOS):
        (images / name).mkdir(parents=True)
        content = []
        for index in range(frames):
            file = f"{name}-{index + 1:07d}.jpg"
            picture = np.full((16, 32, 3), 40 * video + 10 * index, np.uint8)
            assert cv2.imwrite(str(images / name / file), picture)
            content.append({"name": file, "frameIndex": index, "labels": []})
        (labels / f"{name}.json").write_text(json.dumps(content))
    listed = tmp_path / "videos.txt"
    listed.write_text("".join(f"{name}\n" for name in VIDEOS) + "\n")
    for file in ("model.yaml", "model.engine", "model.onnx"):
        (tmp_path / file).write_text(file)
    return [
        *("--frames", str(images), "--labels", str(labels), "--videos", str(listed)),
        *("--model", str(tmp_path / "model.yaml"), "--out", str(tmp_path / "out")),
        *("--engine", str(tmp_path / "model.onnx")),
    ]


class Finder:
    """Finds one box whose score is the grey level of the image."""

    def __init__(self) -> None:
        self.seen: list[int] = []

    def detect(self, image: np.ndarray) -> Detections:
        grey = int(round(float(image.mean())))
        self.seen.append(grey)
        return _frame(([0, 0, 4, 4], grey / 255, 1))


@pytest.fixture
def finder(monkeypatch: pytest.MonkeyPatch) -> Finder:
    found = Finder()
    monkeypatch.setattr(detect_videos, "load_finder", lambda *args: found)
    return found


def test_every_frame_is_detected_in_its_order(tmp_path: Path, finder: Finder) -> None:
    arguments = _data(tmp_path)

    detect_videos.main(arguments)

    out = tmp_path / "out"
    assert finder.seen == [0, 10, 20, 40, 50, 60]
    scores = [frame.scores.tolist() for frame in read_video(out, "b")]
    assert scores == [[np.float32(g / 255)] for g in (40, 50, 60)]
    meta = read_meta(out)
    assert (meta["score_thr"], meta["tensorrt"], meta["built_from"]) == (
        0.01,
        None,
        None,
    )
    assert meta["engine"]["file"] == "model.onnx"
    assert meta["engine"]["sha256"] == detection_files.file_sha256(
        tmp_path / "model.onnx"
    )


def test_a_second_run_does_only_what_is_missing(tmp_path: Path, finder: Finder) -> None:
    arguments = _data(tmp_path)
    detect_videos.main(arguments)
    (tmp_path / "out" / "b.npz").unlink()
    finder.seen.clear()

    detect_videos.main(arguments)

    assert finder.seen == [40, 50, 60]


def test_a_file_with_too_few_frames_is_made_again(
    tmp_path: Path, finder: Finder
) -> None:
    arguments = _data(tmp_path)
    detect_videos.main(arguments)
    write_video(tmp_path / "out", "a", FRAMES[:2])
    finder.seen.clear()

    detect_videos.main(arguments)

    assert finder.seen == [0, 10, 20]


def test_another_threshold_needs_another_folder(tmp_path: Path, finder: Finder) -> None:
    arguments = _data(tmp_path)
    detect_videos.main(arguments)

    with pytest.raises(SystemExit, match="score_thr differ"):
        detect_videos.main([*arguments, "--score-thr", "0.5"])


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda folder: (folder / "a-0000002.jpg").unlink(), "1 of the 3"),
        (lambda folder: (folder / "extra.jpg").write_bytes(b""), "1 images have no"),
        (lambda folder: (folder / "a-0000002.jpg").write_bytes(b"x"), "cannot read"),
    ],
    ids=["missing", "extra", "broken"],
)
def test_frames_that_do_not_fit_the_labels_stop(
    tmp_path: Path, finder: Finder, change, message: str
) -> None:
    arguments = _data(tmp_path)
    change(tmp_path / "images" / "a")

    with pytest.raises(SystemExit, match=message):
        detect_videos.main(arguments)
    assert not (tmp_path / "out" / "a.npz").exists()


def test_the_frames_of_a_label_file_are_numbered_from_zero(tmp_path: Path) -> None:
    path = tmp_path / "a.json"
    path.write_text(json.dumps([{"name": "a-1.jpg", "frameIndex": 1}]))

    with pytest.raises(ValueError, match="not numbered"):
        detect_videos.frame_names(path)


def test_the_validation_split_needs_the_flag(tmp_path: Path, finder: Finder) -> None:
    arguments = _data(tmp_path, split="val")

    with pytest.raises(SystemExit, match="--official-val"):
        detect_videos.main(arguments)
    assert finder.seen == []
    detect_videos.main([*arguments, "--official-val"])
    assert len(finder.seen) == 6


def test_an_empty_list_is_an_error(tmp_path: Path, finder: Finder) -> None:
    arguments = _data(tmp_path)
    (tmp_path / "videos.txt").write_text("\n")

    with pytest.raises(SystemExit, match="names no video"):
        detect_videos.main(arguments)


def test_an_engine_file_loads_the_detector_of_the_program(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(detect_videos, "load_detector", lambda config: config)

    config = detect_videos.load_finder("m.yaml", "m.engine", 0.01)

    assert tuple(config) == ("m.yaml", "m.engine", 0.01)


def test_an_onnx_file_runs_on_the_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    stub = types.ModuleType("export.onnx_engine")
    stub.OnnxEngine = lambda path: ("ONNX Runtime", path)
    monkeypatch.setitem(sys.modules, "export.onnx_engine", stub)

    found = detect_videos.load_finder("models/dfine_s.yaml", "m.onnx", 0.01)

    assert found._engine == ("ONNX Runtime", "m.onnx")
    assert found.class_names[2] == "car"


def test_an_engine_records_the_version_of_tensorrt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub = types.ModuleType("tensorrt")
    stub.__version__ = "1.2.3"
    monkeypatch.setitem(sys.modules, "tensorrt", stub)

    assert detect_videos._tensorrt_version("m.engine") == "1.2.3"
