"""The BDD100K evaluation, on a few hand-written labels. No file of the data set."""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from evaluation import bdd100k_eval
from evaluation.bdd100k import (
    CLASSES,
    PROFILES,
    Noise,
    check_split,
    noisy_detections,
    read_video,
    video_counts,
)
from evaluation.bootstrap import paired_difference, scores

ROOT = Path(__file__).resolve().parents[1]
CAR, TRUCK = CLASSES.index("car"), CLASSES.index("truck")
EXACT = Noise(jitter=0.0, miss=0.0, small_miss=0.0, wrong_label=0.0)


def _label(number: str, x: int, category: str = "car", **attributes: bool) -> dict:
    box = {"x1": x, "y1": 100, "x2": x + 80, "y2": 180}
    return {"id": number, "category": category, "box2d": box, "attributes": attributes}


def _write(folder: Path, name: str, frames: list[list[dict]]) -> Path:
    content = [
        {"videoName": name, "frameIndex": index, "labels": labels}
        for index, labels in enumerate(frames)
    ]
    path = folder / f"{name}.json"
    path.write_text(json.dumps(content))
    return path


def _reported(*rows: tuple[int, list[float], int]) -> tuple:
    """Ids, boxes and classes of one frame."""
    return (
        np.array([row[0] for row in rows], dtype=int),
        np.array([row[1] for row in rows], dtype=float).reshape(-1, 4),
        np.array([row[2] for row in rows], dtype=int),
    )


def _box(x: float, y: float = 100.0) -> list[float]:
    return [y, x, y + 80, x + 80]


def test_a_label_file_is_read_as_truth_and_ignore_regions(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "a",
        [
            [_label("7", 100), _label("3", 300, "pedestrian", crowd=True)],
            [_label("9", 500, "other vehicle"), _label("9b", 600, "truck")],
            [_label("7", 110)],
        ],
    )

    frames = read_video(path)

    assert [frame.truth.ids.tolist() for frame in frames] == [[0], [1], [0]]
    assert [frame.truth.labels.tolist() for frame in frames] == [[CAR], [TRUCK], [CAR]]
    assert frames[0].truth.boxes.tolist() == [[100, 100, 180, 180]]  # y first
    assert frames[0].ignored.tolist() == [_box(300)]
    assert frames[1].ignored.tolist() == [_box(500)]
    assert frames[2].ignored.shape == (0, 4)


def test_an_unknown_category_is_an_error(tmp_path: Path) -> None:
    path = _write(tmp_path, "a", [[_label("1", 100, "tram")]])

    with pytest.raises(ValueError, match="unknown category 'tram'"):
        read_video(path)


def test_frames_must_be_numbered_from_zero(tmp_path: Path) -> None:
    path = tmp_path / "a.json"
    path.write_text(json.dumps([{"frameIndex": 1, "labels": []}]))

    with pytest.raises(ValueError, match="not numbered 0, 1, 2"):
        read_video(path)


def test_a_reported_box_in_an_ignore_region_is_not_counted(tmp_path: Path) -> None:
    region = _label("r", 300, "trailer")
    frames = read_video(_write(tmp_path, "a", [[_label("1", 100), region]]))
    reported = _reported(
        (0, _box(100), CAR),  # matches the car
        (1, _box(300), CAR),  # the region itself
        (2, _box(339), CAR),  # 41 of 80 pixels inside: more than half
        (3, _box(260), CAR),  # half inside: counted
        (4, _box(900), CAR),  # outside
    )

    counts = video_counts(frames, [reported])["all"]

    assert (counts.true, counts.predicted, counts.matched) == (1, 3, 1)


def test_a_box_that_matches_an_object_counts_also_in_a_region(tmp_path: Path) -> None:
    labels = [_label("1", 300), _label("r", 300, "other person")]
    frames = read_video(_write(tmp_path, "a", [labels]))

    counts = video_counts(frames, [_reported((0, _box(300), CAR))])["all"]

    assert (counts.predicted, counts.matched) == (1, 1)


def test_a_category_is_scored_on_its_own(tmp_path: Path) -> None:
    frames = read_video(_write(tmp_path, "a", [[_label("1", 100)]]))

    counts = video_counts(frames, [_reported((0, _box(100), TRUCK))])

    assert (counts["all"].matched, counts["all"].predicted) == (1, 1)
    assert (counts["car"].true, counts["car"].predicted) == (1, 0)
    assert (counts["truck"].true, counts["truck"].predicted) == (0, 1)


def test_without_errors_the_detections_start_with_the_true_boxes(
    tmp_path: Path,
) -> None:
    labels = [_label("1", 100), _label("2", 300, "truck")]
    frames = read_video(_write(tmp_path, "a", [labels] * 20))

    found = noisy_detections(frames, EXACT, seed=0)

    for frame in found:
        assert frame.boxes[:2].tolist() == [_box(100), _box(300)]
        assert frame.labels[:2].tolist() == [CAR, TRUCK]
        assert ((frame.scores[:2] >= 0.41) & (frame.scores[:2] <= 0.99)).all()
        assert set(frame.scores[2:].tolist()) <= {0.5}  # the false boxes
    assert sum(len(frame.boxes) - 2 for frame in found) > 0


def test_the_seed_decides_the_detections(tmp_path: Path) -> None:
    frames = read_video(_write(tmp_path, "a", [[_label("1", 100)]] * 5))
    noise = Noise(jitter=0.05, miss=0.1, small_miss=0.1, wrong_label=0.1)

    first, again, other = (
        noisy_detections(frames, noise, seed)[0].boxes.tolist() for seed in (3, 3, 4)
    )

    assert first == again != other


def test_small_boxes_are_missed_more_often(tmp_path: Path) -> None:
    small = _label("2", 300)
    small["box2d"].update(x2=331, y2=131)  # 31 x 31 pixels
    frames = read_video(_write(tmp_path, "a", [[_label("1", 100), small]] * 10))
    noise = EXACT._replace(small_miss=1.0)

    for frame in noisy_detections(frames, noise, seed=0):
        true = frame.boxes[frame.scores != 0.5]
        assert true.tolist() == [_box(100)]


def test_wrong_labels_are_drawn_from_the_categories(tmp_path: Path) -> None:
    frames = read_video(_write(tmp_path, "a", [[_label("1", 100)]] * 200))
    noise = EXACT._replace(wrong_label=1.0)

    seen = {int(frame.labels[0]) for frame in noisy_detections(frames, noise, seed=0)}

    assert seen == set(range(len(CLASSES)))


def test_the_official_validation_folder_needs_a_flag(tmp_path: Path) -> None:
    val, train = tmp_path / "box_track_20" / "val", tmp_path / "box_track_20" / "train"

    with pytest.raises(SystemExit, match="--official-val"):
        check_split(val, official_val=False)
    check_split(val, official_val=True)
    check_split(train, official_val=False)


def _videos(tmp_path: Path, hits: list[int]) -> list:
    """One car for four frames per video, followed in the first `hits` of them."""
    frames = read_video(_write(tmp_path, "a", [[_label("1", 100)]] * 4))
    seen, nothing = _reported((0, _box(100), CAR)), _reported()
    return [video_counts(frames, [seen] * n + [nothing] * (4 - n)) for n in hits]


def test_scores_add_the_videos_up(tmp_path: Path) -> None:
    found = scores(_videos(tmp_path, [4, 2]))

    assert found["all"]["MOTA"] == pytest.approx(6 / 8)
    assert found["all"]["IDF1"] == pytest.approx(2 * 6 / (8 + 6))
    # only the car has true boxes, so it alone makes the mean
    assert list(found["classes"]) == ["car"]
    assert found["mean"] == found["classes"]["car"] == found["all"]


def test_the_same_output_twice_has_no_difference(tmp_path: Path) -> None:
    videos = _videos(tmp_path, [4, 2, 3])

    difference = paired_difference(videos, videos, repeats=50)

    for group in ("all", "mean"):
        assert difference[group]["MOTA"] == [0, 0, 0]


def test_the_interval_of_a_better_tracker_is_above_zero(tmp_path: Path) -> None:
    worse, better = _videos(tmp_path, [1, 2, 3]), _videos(tmp_path, [3, 3, 4])

    difference, low, high = paired_difference(worse, better, repeats=200)["all"]["MOTA"]

    assert difference == pytest.approx((10 - 6) / 12)
    assert 0 < low <= difference <= high
    assert low < high


def test_two_runs_must_have_the_same_videos(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="1 and 2 videos"):
        paired_difference(_videos(tmp_path, [4]), _videos(tmp_path, [4, 4]))


@pytest.fixture
def labels(tmp_path: Path) -> Path:
    folder = tmp_path / "box_track_20" / "train"
    folder.mkdir(parents=True)
    _write(folder, "a", [[_label("1", 100), _label("2", 500, "truck")]] * 8)
    _write(folder, "b", [[_label("1", 200, "pedestrian")]] * 8)
    return folder


def _run(labels: Path, out: Path, *extra: str) -> dict:
    command = ["run", "--labels", str(labels), "--noise", "normal", "--jobs", "1"]
    bdd100k_eval.main([*command, "--out", str(out), *extra])
    return json.loads(out.read_text())


def test_a_run_writes_scores_and_where_they_come_from(
    labels: Path, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    report = _run(labels, tmp_path / "a.json")

    data = report["data"]
    assert (data["split"], data["videos"], data["frames"]) == ("train", 2, 16)
    assert report["tracker"]["which"] == "program"
    assert report["errors"] == {}
    assert list(report["scores"]["classes"]) == ["pedestrian", "car", "truck"]
    assert "| mean of the categories |" in capsys.readouterr().out


def test_the_new_tracker_can_be_measured_and_compared(
    labels: Path, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    first = _run(labels, tmp_path / "a.json")
    second = _run(labels, tmp_path / "b.json", "--new")
    capsys.readouterr()

    reports = [str(tmp_path / "a.json"), str(tmp_path / "b.json")]
    bdd100k_eval.main(["compare", *reports, "--repeats", "20"])

    assert second["tracker"]["which"] == "tracking.Tracker"
    assert second["tracker"]["settings"]["iou_threshold"] == 0.2
    assert first["detections"] == second["detections"]
    assert "| all |" in capsys.readouterr().out


def test_another_tree_gives_the_same_as_this_one(labels: Path, tmp_path: Path) -> None:
    here = _run(labels, tmp_path / "a.json")
    listed = tmp_path / "videos.txt"
    listed.write_text("a\nb\n")

    there = _run(
        labels,
        tmp_path / "b.json",
        *("--videos", str(listed), "--tree", str(ROOT), "--python", sys.executable),
    )

    assert there["videos"] == here["videos"]


def test_runs_with_other_detections_are_not_compared(
    labels: Path, tmp_path: Path
) -> None:
    _run(labels, tmp_path / "a.json")
    second = _run(labels, tmp_path / "b.json")
    second["detections"]["input_sha256"] = "0" * 64
    (tmp_path / "b.json").write_text(json.dumps(second))

    with pytest.raises(SystemExit, match="same detections"):
        bdd100k_eval.main(
            ["compare", str(tmp_path / "a.json"), str(tmp_path / "b.json")]
        )


@pytest.mark.parametrize(
    "extra", [["--tree", "."], ["--python", "x"]], ids=["tree", "python"]
)
def test_a_tree_needs_its_interpreter(labels: Path, extra: list[str]) -> None:
    with pytest.raises(SystemExit):
        _run(labels, labels / "out.txt", *extra)


@pytest.mark.parametrize("noise, first_seed", [("normal", 0), ("hard", 1000)])
def test_the_seed_of_a_video_is_its_place_in_the_list(
    tmp_path: Path, noise: str, first_seed: int
) -> None:
    path = _write(tmp_path, "a", [[_label("1", 100)]] * 5)

    _, inputs = bdd100k_eval._prepare(path, noise, 2)

    expected = noisy_detections(read_video(path), PROFILES[noise], first_seed + 2)
    assert [frame[0].tolist() for frame in inputs] == [
        frame.boxes.tolist() for frame in expected
    ]


def test_a_run_on_the_validation_folder_needs_the_flag(tmp_path: Path) -> None:
    folder = tmp_path / "box_track_20" / "val"
    folder.mkdir(parents=True)
    _write(folder, "a", [[_label("1", 100)]] * 3)

    with pytest.raises(SystemExit, match="--official-val"):
        _run(folder, tmp_path / "a.json")
    report = _run(folder, tmp_path / "a.json", "--official-val")

    assert report["data"]["split"] == "val"


def test_another_tree_is_measured_with_its_own_settings(
    labels: Path, tmp_path: Path
) -> None:
    tree = tmp_path / "tree"
    shutil.copytree(ROOT / "tracking", tree / "tracking")
    for source in ROOT.glob("*.py"):
        shutil.copy(source, tree)
    config = yaml.safe_load((ROOT / "inference.yaml").read_text())
    config["tracker"]["max_age"] = 7
    (tree / "inference.yaml").write_text(yaml.safe_dump(config))

    report = _run(
        labels, tmp_path / "a.json", "--tree", str(tree), "--python", sys.executable
    )

    assert report["tracker"]["settings"]["max_age"] == 7


def test_a_folder_without_labels_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="no label file"):
        _run(tmp_path, tmp_path / "a.json")
