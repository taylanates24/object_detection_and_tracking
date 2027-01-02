"""The order of the work of the C++ detector, on a GPU that is not there.

The same rules as in tests/test_cuda_detector.py. What CUDA and TensorRT do is tested in
tests/cpp/test_gpu.py.
"""

import pytest

from tests.cpp.tools import run_tool

QUEUED = ["stage", "queue"]  # what is done for one picture, without and with a graph
FROM_GRAPH = ["stage", "launch"]


def _steps(
    *commands: str, one_piece: int = 1, fails: str = "nothing", batch: int = 1
) -> list:
    """Return what the detector orders for each command, and how each command ends."""
    lines = run_tool(
        "detector_steps", one_piece, fails, batch, data="\n".join(commands).encode()
    )
    done: list[list[str]] = [[]]
    for line in lines.decode().splitlines():
        done[-1].append(line)
        if line.startswith(("ok", "error")):
            done.append([])
    assert done.pop()[-1] == "destroy"
    return done


def _box(shade: int, height: int = 32) -> str:
    """Return the line of the object in a picture of 2 * height x height."""
    scale = 32 / height
    sides = (4, 8 + shade, 28, 40 + shade)  # y1, x1, y2, x2
    return "box " + " ".join(f"{side / scale:g}" for side in sides)


def test_a_picture_is_queued_at_its_start_and_waited_for_when_asked() -> None:
    steps = _steps("start 64 128 0", "detect 0", "detect 0")

    assert steps == [
        [*QUEUED, "ok"],
        ["wait", _box(0, 64), "ok"],
        [_box(0, 64), "ok"],  # not waited for again
    ]


def test_the_two_sides_of_a_picture_have_scales_of_their_own() -> None:
    (_, box, _), *_ = _steps("start 32 128 0", "detect 0")[1:]

    assert box == "box 4 16 28 80"  # y1, x1, y2, x2: only the width is halved


def test_the_work_is_captured_at_the_second_picture_of_a_size() -> None:
    steps = _steps(*["start 32 64 1"] * 3)

    assert steps == [
        [*QUEUED, "ok"],
        ["wait", "capture", *FROM_GRAPH, "ok one piece"],
        ["wait", *FROM_GRAPH, "ok one piece"],
    ]


def test_the_graph_goes_before_the_memory_of_another_size_is_made() -> None:
    steps = _steps(*["start 32 64 1"] * 2, *["start 64 128 1"] * 2)

    assert steps[2:] == [
        ["wait", "forget", *QUEUED, "ok"],
        ["wait", "capture", *FROM_GRAPH, "ok one piece"],
    ]


@pytest.mark.parametrize("other", ["64 64", "32 128"])
def test_one_other_side_is_another_size(other: str) -> None:
    steps = _steps("start 32 64 1", f"start {other} 1", "start 32 64 1")

    assert steps[1:] == [["wait", *QUEUED, "ok"]] * 2  # sizes that take turns


def test_without_graphs_every_picture_is_queued_step_by_step() -> None:
    steps = _steps(*["start 32 64 1"] * 3, one_piece=0)

    assert steps[1:] == [["wait", *QUEUED, "ok"]] * 2


def test_a_capture_that_fails_is_tried_once_and_the_work_goes_on() -> None:
    steps = _steps(*["start 32 64 1"] * 3, "detect 2", fails="capture")

    assert steps[1:] == [
        ["wait", "capture", *QUEUED, "ok"],
        ["wait", *QUEUED, "ok"],
        ["wait", _box(1), "ok"],
    ]


@pytest.mark.parametrize("one_piece", [0, 1])
def test_a_picture_keeps_its_detections_when_the_next_one_is_started(
    one_piece: int,
) -> None:
    shades = [0, 3, 5, 9, 14]
    commands = [f"start 32 64 {shade}" for shade in shades]
    asked = [f"detect {number}" for number in range(len(shades))]

    steps = _steps(*commands, *asked, one_piece=one_piece)

    boxes = [line for step in steps[5:] for line in step if line.startswith("box")]
    assert boxes == [_box(shade) for shade in shades]


def test_an_error_of_a_run_is_the_error_of_its_picture() -> None:
    steps = _steps(
        "start 32 64 0",
        "start 32 64 1",
        "detect 0",
        "start 32 64 2",
        "detect 1",
        fails="wait",
    )

    assert steps[1:] == [
        ["wait", "error the run failed"],
        ["error the run failed"],  # not what the memory holds now
        ["capture", *FROM_GRAPH, "ok one piece"],  # the detector can go on
        ["wait", _box(2), "ok one piece"],
    ]


def test_waiting_ends_what_was_started() -> None:
    steps = _steps("wait", "start 32 64 0", "wait", "wait")

    assert steps == [["ok"], [*QUEUED, "ok"], ["wait", "ok"], ["ok"]]


def test_a_detector_that_goes_waits_for_the_gpu() -> None:
    lines = run_tool("detector_steps", 1, "nothing", data=b"start 32 64 0")

    assert lines.decode().split() == [*QUEUED, "ok", "wait", "destroy"]


def test_a_picture_without_a_pixel_is_refused() -> None:
    steps = _steps("start 32 64 0", "start 0 64 0", "detect 0")

    assert steps[1:] == [
        ["error a picture has no pixel"],
        ["wait", _box(0), "ok"],
    ]


def test_the_pictures_of_a_run_are_queued_once_and_keep_their_places() -> None:
    steps = _steps(
        "group 32 64 3 0 3 5",
        "detect 2",
        "detect 0",
        "detect 1",
        batch=3,
    )

    assert steps == [
        ["stage 3", "queue", "ok"],
        ["wait", _box(5), "ok"],  # one wait for the whole run
        [_box(0), "ok"],
        [_box(3), "ok"],
    ]


def test_a_run_that_is_not_full_gives_only_its_pictures() -> None:
    steps = _steps(
        "group 32 64 3 1 2 3",
        "group 32 64 1 9",
        "detect 3",
        "detect 4",
        "detect 2",
        batch=3,
    )

    assert steps[1] == ["wait", "capture", "stage 1", "launch", "ok one piece"]
    assert steps[2] == ["wait", _box(9), "ok one piece"]
    assert steps[3][0].startswith("error")  # no picture was started on that place
    assert steps[4] == [_box(3), "ok one piece"]  # of the run before


def test_an_error_of_a_run_is_the_error_of_all_its_pictures() -> None:
    steps = _steps("group 32 64 2 0 1", "detect 0", "detect 1", fails="wait", batch=2)

    assert steps[1:] == [["wait", "error the run failed"], ["error the run failed"]]


@pytest.mark.parametrize(
    "command, error",
    [
        ("group 32 64 3 0 1 2", "error a run takes 1 to 2 pictures, not 3"),
        ("group 32 64 0", "error a run takes 1 to 2 pictures, not 0"),
        ("mixed", "error the pictures of a run must have one size"),
    ],
)
def test_pictures_that_cannot_be_one_run_are_refused(command: str, error: str) -> None:
    steps = _steps("group 32 64 2 0 1", command, "detect 1", batch=2)

    assert steps[1:] == [[error], ["wait", _box(1), "ok"]]
