from collections import deque

import numpy as np
from scipy.optimize import linear_sum_assignment

from tracker import Tracker
from utils import calc_iou


def drop_boxes_that_are_not_finite(
    z_box: list[np.ndarray], labels: np.ndarray, scores: np.ndarray
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """Drop the detections with a NaN or infinite coordinate.

    The tracker cannot use such a box. The rest of the frame is processed as
    usual. Dropped boxes are not counted or logged, so a detector that keeps
    producing them is not noticed here.

    Args:
        z_box (list[np.ndarray]): Detection bounding boxes.
        labels (np.ndarray): The class of each detection.
        scores (np.ndarray): The confidence score of each detection.

    Returns:
        tuple[list[np.ndarray], np.ndarray, np.ndarray]: The three inputs without
            the dropped detections.
    """
    keep = [i for i, box in enumerate(z_box) if np.isfinite(box).all()]
    return [z_box[i] for i in keep], labels[keep], scores[keep]


def process_unmatched_detections(  # noqa: PLR0913 -- goes away when the tracker is rewritten
    z_box: list[np.ndarray],
    unmatched_dets: np.ndarray,
    x_box: list[list[int]],
    tracker_list: list[Tracker],
    track_id_list: deque[int],
    labels: list[int],
    scores: np.ndarray,
) -> None:
    """Creates new tracker for new detections and updates the trackers.

    Args:
        z_box (list[np.ndarray]): Detection bounding boxes.
        unmatched_dets (np.ndarray): The array of unmatched (new) detections.
        x_box (list[list[int]]): The bounding boxes coming from trackers.
        tracker_list (list[Tracker]): The list of tracker objects.
        track_id_list (deque[int]): The list of tracker IDs.
        labels (list[int]): The labels of detected object in the image.
        scores (np.ndarray): The confidence scores of detected object in the image.
    """

    for idx in unmatched_dets:
        z = z_box[idx]
        label = labels[idx]
        score = scores[idx]

        z = np.expand_dims(z, axis=0).T
        tmp_trk = Tracker()

        x = np.array(
            [z[0, 0], 0, z[1, 0], 0, z[2, 0], 0, z[3, 0], 0], dtype=float
        ).reshape(-1, 1)
        tmp_trk.x_state = x
        tmp_trk.predict_only()

        x_state = tmp_trk.x_state.T[0].tolist()
        x_state = [x_state[0], x_state[2], x_state[4], x_state[6]]
        tmp_trk.box = x_state
        tmp_trk.id = track_id_list.popleft()  # assign an ID for the tracker
        tracker_list.append(tmp_trk)
        x_box.append(x_state)
        tmp_trk.label = label
        tmp_trk.score = score


def process_matched_detections(  # noqa: PLR0913 -- goes away when the tracker is rewritten
    matched: np.ndarray,
    z_box: list[np.ndarray],
    x_box: list[list[int]],
    tracker_list: list[Tracker],
    labels: np.ndarray,
    scores: np.ndarray,
) -> None:
    """Run the Kalman prediction and update of every matched tracker.

    Each tracker comes with a detection.

    Args:
        matched (np.ndarray): The array of matched trackers and detections.
        z_box (list[np.ndarray]): Detection bounding boxes.
        x_box (list[list[int]]): Tracker bounding boxes
        tracker_list (list[Tracker]): The list of tracker objects.
        labels (np.ndarray): The labels of detected object in the image.
        scores (np.ndarray): The confidence scores of detected object in the image.
    """
    for trk_idx, det_idx in matched:
        z = z_box[det_idx]
        label = labels[det_idx]
        score = scores[det_idx]

        z = np.expand_dims(z, axis=0).T

        tmp_trk = tracker_list[trk_idx]

        tmp_trk.prediction_and_update(z)

        x_state = tmp_trk.x_state.T[0].tolist()
        x_state = [x_state[0], x_state[2], x_state[4], x_state[6]]
        x_box[trk_idx] = x_state

        tmp_trk.box = x_state
        tmp_trk.hits += 1
        tmp_trk.no_losses = 0
        tmp_trk.label = label
        tmp_trk.score = score


def process_unmatched_trackers(
    unmatched_trks: np.ndarray, x_box: list[list[int]], tracker_list: list[Tracker]
) -> None:
    """Checks the unmatched trackers state and predicts new location of objects.

    Args:
        unmatched_trks (np.ndarray): Indices of the trackers without a detection.
        x_box (list[list[int]]): Tracker bounding boxes, updated in place.
        tracker_list (list[Tracker]): The list of tracker objects.
    """
    for trk_idx in unmatched_trks:
        tmp_trk = tracker_list[trk_idx]
        tmp_trk.no_losses += 1
        tmp_trk.predict_only()
        x_state = tmp_trk.x_state.T[0]
        x_state = [x_state[0], x_state[2], x_state[4], x_state[6]]
        tmp_trk.box = x_state
        x_box[trk_idx] = x_state


def assign_detections_to_trackers(
    trackers: list[list[int]], detections: list[np.ndarray], iou_thr: float = 0.3
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Matches the detections and the trackers using the Hungarian algorithm.

    Args:
        trackers (list[list[int]]): Bounding boxes of the trackers.
        detections (list[np.ndarray]): The bounding boxes of detected objects in
            the frame.
        iou_thr (float, optional): The IOU threshold. This is used to match
            two objects in consecutive frames. Defaults to 0.3.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: Matched (tracker, detection)
            pairs, unmatched detections and unmatched trackers.
    """
    IOU_mat = np.zeros((len(trackers), len(detections)), dtype=np.float32)

    if len(trackers) and len(detections):
        IOU_mat = calc_iou(np.array(trackers), np.array(detections))

    matched_idx = np.stack(linear_sum_assignment(-IOU_mat), axis=1)

    unmatched_trackers, unmatched_detections = [], []

    for t in range(len(trackers)):
        if t not in matched_idx[:, 0]:
            unmatched_trackers.append(t)

    for d in range(len(detections)):
        if d not in matched_idx[:, 1]:
            unmatched_detections.append(d)

    pairs = []

    for m in matched_idx:
        if IOU_mat[m[0], m[1]] < iou_thr:
            unmatched_trackers.append(m[0])
            unmatched_detections.append(m[1])
        else:
            pairs.append(m.reshape(1, 2))

    matches = np.concatenate(pairs, axis=0) if pairs else np.empty((0, 2), dtype=int)

    return matches, np.array(sorted(unmatched_detections)), np.array(unmatched_trackers)
