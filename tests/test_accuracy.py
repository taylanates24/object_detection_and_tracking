"""The synthetic scenes and the accuracy measured on them."""

import copy
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from evaluation import update
from evaluation.drops import differences, drops, main
from evaluation.replay import new_session, replay
from evaluation.runner import in_tree, load_settings, measure, prepare
from evaluation.scenes import (
    SCENES,
    Noise,
    Scene,
    Trajectory,
    detections,
    input_digest,
    truth,
)
from tests.golden.harness import import_program

SETTINGS = {
    "iou_threshold": 0.2,
    "min_hits": 2,
    "max_age": 1.0,
    "keep_lost": 0.1,
    "skip_frame": 0,
}
NOTHING = (np.zeros((0, 4)), np.zeros(0, dtype=int), np.zeros(0))


def _car(x: float) -> tuple:
    """The detections of a frame with one object."""
    box = np.array([[100.0, x, 180.0, x + 80.0]])
    return box, np.array([2]), np.array([0.9])


@pytest.mark.parametrize("name", sorted(SCENES))
def test_a_scene_is_the_same_every_time(name: str) -> None:
    scene = SCENES[name]
    first, second = truth(scene), truth(scene)
    assert input_digest(first, detections(scene, first)) == input_digest(
        second, detections(scene, second)
    )


def test_scene_boxes_are_rounded_to_four_decimals() -> None:
    scene = SCENES["missed"]
    true = truth(scene)
    for frame in (*true, *detections(scene, true)):
        assert np.array_equal(frame.boxes, frame.boxes.round(4))


def test_the_input_digest_sees_a_change_in_the_last_decimal() -> None:
    scene = SCENES["crossing"]
    true = truth(scene)
    found = detections(scene, true)
    before = input_digest(true, found)
    found[10].boxes[0, 0] += 0.0001
    assert input_digest(true, found) != before


def test_the_bad_boxes_reach_the_tracker_input() -> None:
    scene = SCENES["invalid_box"]
    found = detections(scene, truth(scene))
    bad = [n for n, frame in enumerate(found) if not np.isfinite(frame.boxes).all()]
    assert bad == [20, 40]


def test_the_runner_reports_what_is_drawn() -> None:
    session = new_session(import_program(), {**SETTINGS, "min_hits": 3}, 30)
    for number in (0, 1):  # not detected often enough yet
        ids, boxes, labels = session.step(number, _car(100))
        assert (ids.tolist(), boxes.shape, labels.shape) == ([], (0, 4), (0,))
    ids, boxes, labels = session.step(2, _car(100))
    assert (ids.tolist(), labels.tolist()) == ([0], [2])
    assert boxes[0] == pytest.approx([100, 100, 180, 180], abs=1)


@pytest.mark.parametrize("fps, lost_frames", [(30, 3), (10, 1), (5, 0)])
def test_the_box_of_a_lost_object_is_reported_for_keep_lost_seconds(
    fps: float, lost_frames: int
) -> None:
    frames = [_car(100)] * 2 + [NOTHING] * 5
    reported, error = replay(import_program(), frames, SETTINGS, fps)
    shown = [len(ids) for ids, _, _ in reported]
    assert shown == [0, 1] + [1] * lost_frames + [0] * (5 - lost_frames)
    assert error is None


def test_after_a_crash_nothing_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    program = import_program()
    process_frame = program.process_frame

    calls: list = []

    def fail_in_frame_2(
        image: None, detector: object, tracker: object, dt: float
    ) -> object:
        calls.append(dt)
        if len(calls) == 3:
            raise ValueError("boom")
        return process_frame(image, detector, tracker, dt)

    monkeypatch.setattr(program, "process_frame", fail_in_frame_2)
    reported, error = replay(program, [_car(100)] * 5, SETTINGS)
    # a new track is drawn from its second frame on
    assert [len(ids) for ids, _, _ in reported] == [0, 1, 0, 0, 0]
    assert error == "ValueError in frame 2"


OLD_TREE = {  # the program as it was before it moved into a package
    "inference.py": """
from tracking import Tracker


def process_frame(image, detector, tracker, dt):
    return tracker.update(detector.detect(image), dt)
""",
    "config.py": """
from types import SimpleNamespace


def read_settings(section, name):
    return SimpleNamespace(
        tracker=section["min_hits"], detects_on=lambda number: True, keep_lost=0.0
    )
""",
    "tracking.py": """
from collections import namedtuple

Detections = namedtuple("Detections", "boxes scores labels")
Shown = namedtuple("Shown", "ids boxes labels")


class Tracker:
    def __init__(self, min_hits):
        self.min_hits = min_hits

    def update(self, found, dt):
        assert type(found) is Detections
        ids = found.labels * 0 + 100 * self.min_hits
        shown = Shown(ids, found.boxes, found.labels)
        return type("Tracks", (), {"visible": lambda self, keep_lost: shown})()
""",
}


def test_an_older_tree_runs_its_own_program_and_not_the_package(tmp_path: Path) -> None:
    for name, text in OLD_TREE.items():
        (tmp_path / name).write_text(text)
    settings = {**SETTINGS, "min_hits": 7}

    outputs = in_tree(
        tmp_path, sys.executable, {"one": [_car(100)]}, settings, {"one": 30.0}
    )

    [(ids, _, labels)], error = outputs["one"]
    assert (ids.tolist(), labels.tolist(), error) == ([700], [2], None)


def test_detections_at_or_below_the_score_threshold_are_dropped() -> None:
    def one_object(rng: np.random.RandomState) -> list[Trajectory]:
        return [Trajectory(0, 0, 100, 100, 0, 0, 80, 80)]

    for score, kept in ((0.4, 0), (0.4001, 1)):  # as `postprocess`: score > thr
        scene = Scene(1, 1, one_object, Noise(score=score, score_spread=0))
        assert len(prepare(scene, 0.4).inputs[0][0]) == kept


def test_the_settings_are_those_of_inference_yaml() -> None:
    assert load_settings() == {**SETTINGS, "score_thr": 0.4}


def test_the_settings_of_another_tree_come_with_the_threshold_of_this_one(
    tmp_path: Path,
) -> None:
    (tmp_path / "inference.yaml").write_text(
        "tracker: {max_age: 3, iou_thr: 0.3}\ndetector: {score_thr: 0.9}\n"
    )

    assert load_settings(tmp_path) == {"max_age": 3, "iou_thr": 0.3, "score_thr": 0.4}


def _first_program() -> types.SimpleNamespace:
    """A module like `inference.py` at `v0-legacy`: it draws in `process_frame`."""
    module = types.SimpleNamespace(draw_boxes=None)

    def process_frame(img: None, detector: object, *rest: object) -> None:
        _, _, _, tracker_list, track_ids, colors, *_ = rest
        boxes, labels, _ = detector.detect_image(img)
        for box, label in zip(boxes, labels, strict=True):
            track = types.SimpleNamespace(
                id=next(track_ids), box=list(box), label=label
            )
            tracker_list.append(track)
            module.draw_boxes(img, track.box, 2, (), label, 0.9, colors)

    module.process_frame = process_frame
    return module


def test_a_tree_that_draws_in_process_frame_is_still_replayed() -> None:
    settings = {"max_age": 3, "min_hits": 1, "skip_frame": 0, "iou_thr": 0.3}

    reported, error = replay(_first_program(), [_car(100), _car(110)], settings)

    assert error is None
    assert [ids.tolist() for ids, _, _ in reported] == [[0], [1]]
    assert [boxes[0, 1] for _, boxes, _ in reported] == [100, 110]
    assert [labels.tolist() for _, _, labels in reported] == [[2], [2]]


@pytest.fixture(scope="module")
def measured() -> dict:
    return measure()


@pytest.fixture
def recorded() -> dict:
    return json.loads(update.BASELINE.read_text())


def test_the_accuracy_is_the_recorded_one(measured: dict, recorded: dict) -> None:
    # a different input first: its scores cannot be compared with the recorded ones
    inputs = [
        f"{name}: input sha256 {scene['input_sha256'][:12]} is recorded, "
        f"{measured['scenes'][name]['input_sha256'][:12]} was generated"
        for name, scene in recorded["scenes"].items()
        if name in measured["scenes"]
        and scene["input_sha256"] != measured["scenes"][name]["input_sha256"]
    ]
    if inputs:
        pytest.fail(
            "The input of these scenes is not the recorded one, so their scores "
            "cannot be compared. If the scenes were changed on purpose, run "
            "`python -m evaluation.update`.\n" + "\n".join(inputs),
            pytrace=False,
        )
    lines = differences(recorded, measured)
    if lines:
        pytest.fail(
            "The accuracy changed. If this is intended, run "
            "`python -m evaluation.update` and commit evaluation/baseline.json.\n"
            + "\n".join(lines),
            pytrace=False,
        )


def test_a_value_off_by_more_than_the_tolerance_is_reported(recorded: dict) -> None:
    other = copy.deepcopy(recorded)
    other["scenes"]["slow"]["HOTA"] += 5e-7
    assert differences(recorded, other) == []
    other["scenes"]["slow"]["HOTA"] += 0.001
    old, new = recorded["scenes"]["slow"]["HOTA"], other["scenes"]["slow"]["HOTA"]
    assert differences(recorded, other) == [
        f"slow HOTA: {100 * old:.4f} -> {100 * new:.4f}"
    ]


def test_other_differences_are_reported(recorded: dict) -> None:
    other = copy.deepcopy(recorded)
    del other["scenes"]["slow"]
    other["scenes"]["new"] = other["scenes"]["jitter"]
    other["settings"]["max_age"] = 5
    other["scenes"]["rush"]["error"] = "ValueError in frame 7"
    lines = differences(recorded, other)
    assert "settings max_age: 1.0 -> 5" in lines
    assert "slow: recorded, but not measured any more" in lines
    assert "new: measured, but not recorded yet" in lines
    before = recorded["scenes"]["rush"]["error"]
    assert f"rush error: {before} -> ValueError in frame 7" in lines


def test_update_records_the_measured_values(
    recorded: dict,
    measured: dict,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    old = copy.deepcopy(recorded)
    old["scenes"]["slow"]["IDF1"] = 0.5
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(old))
    monkeypatch.setattr(update, "BASELINE", baseline)
    monkeypatch.setattr(update, "measure", lambda: measured)
    monkeypatch.delenv("CI", raising=False)
    assert update.main() == 0
    assert json.loads(baseline.read_text()) == measured
    new = 100 * measured["scenes"]["slow"]["IDF1"]
    assert f"50.00 → {new:.2f}" in capsys.readouterr().out


def test_update_refuses_to_run_in_ci(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CI", "true")
    monkeypatch.setattr(update, "BASELINE", None)  # any use of it would fail
    assert update.main() == 1


def _changed(report: dict, row: str, **values: object) -> dict:
    """A copy of a report with new values in a scene, in the total or in the mean."""
    copied = copy.deepcopy(report)
    target = copied[row] if row in copied else copied["scenes"][row]
    target.update(values)
    return copied


@pytest.mark.parametrize("row", ["slow", "total", "mean"])
@pytest.mark.parametrize("score", ["HOTA", "IDF1", "MOTA"])
def test_a_lower_score_is_a_drop(recorded: dict, row: str, score: str) -> None:
    old = (recorded[row] if row in recorded else recorded["scenes"][row])[score]
    lower = _changed(recorded, row, **{score: old - 0.01})
    assert drops(recorded, lower) == [
        f"{row} {score}: {100 * old:.4f} -> {100 * old - 1:.4f}"
    ]
    assert drops(lower, recorded) == []  # a higher score is not


def test_a_removed_scene_and_a_changed_input_are_drops(recorded: dict) -> None:
    removed = copy.deepcopy(recorded)
    del removed["scenes"]["slow"]
    assert drops(recorded, removed) == ["slow: the scene was removed"]
    other_input = _changed(recorded, "slow", input_sha256="0" * 64)
    assert drops(recorded, other_input) == [
        "slow: the input changed, its scores cannot be compared"
    ]


def test_an_added_scene_is_not_a_drop(recorded: dict) -> None:
    added = _changed(recorded, "total", HOTA=0.0)
    added["scenes"]["new"] = added["scenes"]["rush"]
    assert drops(recorded, added) == []


@pytest.mark.parametrize(
    "description, status",
    [
        ("", 1),
        ("Removes dead tracks.", 1),
        ("Accuracy drop: the old code revived dead tracks, which helped here.", 0),
        ("Text before.\r\nAccuracy drop: expected\r\n", 0),
        ("Accuracy drop:", 1),
        ("Accuracy drop:   \nA reason on the next line.", 1),
        ("We need no 'Accuracy drop: x' here.", 1),
        ("$(exit 0) `exit 0`", 1),
    ],
)
def test_a_drop_needs_a_reason_in_the_description(
    recorded: dict,
    description: str,
    status: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = [tmp_path / "old.json", tmp_path / "new.json"]
    paths[0].write_text(json.dumps(recorded))
    paths[1].write_text(json.dumps(_changed(recorded, "slow", HOTA=0.1)))
    monkeypatch.setenv("BODY", description)
    assert main([str(path) for path in paths]) == status


def test_no_reason_is_needed_without_a_drop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("BODY", raising=False)
    assert main([str(update.BASELINE)] * 2) == 0


def test_every_scene_has_30_frames_per_second_but_low_fps() -> None:
    assert {name: scene.fps for name, scene in SCENES.items() if scene.fps != 30} == {
        "low_fps": 5
    }


def test_the_replayed_program_gets_no_detections_on_skipped_frames() -> None:
    settings = {**SETTINGS, "skip_frame": 2}

    reported, _ = replay(import_program(), [_car(100)] * 6, settings)

    assert [len(ids) for ids, _, _ in reported] == [0, 0, 0, 1, 1, 1]
