import numpy as np
import pytest

from process import assign_detections_to_trackers
from tests.golden.harness import record
from tests.golden.scenes import Detection

BOX = [0, 0, 100, 100]


def test_iou_equal_to_threshold_is_a_match() -> None:
    # 10x10 and 10x5 pixels, one inside the other: the IoU is exactly 0.5
    matches, new, lost = assign_detections_to_trackers(
        [[0, 0, 9, 9]], [np.array([0, 0, 9, 4])], iou_thr=0.5
    )
    assert matches.tolist() == [[0, 0]]
    assert len(new) == len(lost) == 0


@pytest.mark.parametrize(
    "tracks, detections, new, lost",
    [([], [], 0, 0), ([BOX], [], 0, 1), ([], [BOX], 1, 0)],
    ids=["nothing", "tracks only", "detections only"],
)
def test_nothing_to_match(tracks: list, detections: list, new: int, lost: int) -> None:
    matches, unmatched_detections, unmatched_tracks = assign_detections_to_trackers(
        tracks, detections
    )
    assert matches.shape == (0, 2)
    assert (len(unmatched_detections), len(unmatched_tracks)) == (new, lost)


def test_a_lone_object_keeps_its_id() -> None:
    lines = record([[Detection(100.0, 100.0, 180.0, 180.0, 2, 0.9)]] * 3)
    assert [line.split(",")[2] for line in lines if line.startswith("T,")] == ["0"] * 3
