"""Objects that appear together get their ids in detection order.

The order used to depend on the assignment library.
"""

from process import assign_detections_to_trackers


def test_unmatched_detections_keep_detection_order() -> None:
    far_track = [500, 500, 560, 560]
    new_objects = [[0, 0, 10, 10], [100, 100, 110, 110]]

    _, unmatched_detections, _ = assign_detections_to_trackers([far_track], new_objects)

    assert unmatched_detections.tolist() == [0, 1]
