import argparse
import itertools
import time
from collections.abc import Iterator

import cv2
import numpy as np
import yaml

from detector import Detector
from process import (
    assign_detections_to_trackers,
    drop_boxes_that_are_not_finite,
    process_matched_detections,
    process_unmatched_detections,
    process_unmatched_trackers,
)
from utils import draw_boxes


def process_frame(  # noqa: C901, PLR0913 -- split up in the tracker rewrite
    img: np.ndarray,
    detector: Detector,
    frame_count: int,
    max_age: int,
    min_hits: int,
    tracker_list: list,
    track_ids: Iterator[int],
    colors: list[tuple[int]],
    num_skip_frame: int,
    iou_thr: float = 0.3,
) -> np.ndarray:
    """The function which processes the frame, detects the objects and tracks them.

    Args:
        img (np.ndarray): Input image.
        detector (Detector): TensorRT detection module.
        frame_count (int): The current frame number.
        max_age (int): A tracker will be deleted if there is no
            detection until the max_age.
        min_hits (int): If a detection show up min_hits time, a tracker
            will be assignet to that detection.
        tracker_list (List): The list of tracker objects.
        track_ids (Iterator[int]): Gives the ID of every new track.
        colors (List[Tuple[int]]): The colors of each classes in the dataset.
        num_skip_frame (int): Number of frames which passes the detection,
            only goes to tracker.
        iou_thr (float, optional): The threshold in which SORT algorithm uses to
            assign two object in two consecutive
                frames. Defaults to 0.3.

    Returns:
        np.ndarray: The image with tracker bounding boxes.
    """

    if frame_count % (num_skip_frame + 1) == 0:
        z_box, labels, scores = drop_boxes_that_are_not_finite(
            *detector.detect_image(img)
        )

    else:
        z_box, labels, scores = [], [], []

    x_box = []

    if len(tracker_list) > 0:
        for trk in tracker_list:
            x_box.append(trk.box)

    matched, unmatched_dets, unmatched_trks = assign_detections_to_trackers(
        x_box, z_box, iou_thr=iou_thr
    )

    if matched.size > 0:
        process_matched_detections(matched, z_box, x_box, tracker_list, labels, scores)

    if len(unmatched_dets) > 0:
        process_unmatched_detections(
            z_box, unmatched_dets, x_box, tracker_list, track_ids, labels, scores
        )

    if len(unmatched_trks) > 0:
        process_unmatched_trackers(unmatched_trks, x_box, tracker_list)

    for trk in tracker_list:
        if (trk.hits >= min_hits) and (trk.no_losses <= max_age):
            x_cv2 = trk.box
            label = trk.label
            score = trk.score
            img = draw_boxes(
                img, x_cv2, 2, detector.detector.CLASSES, label, score, colors
            )

    # in place: the caller keeps this list between frames
    tracker_list[:] = [x for x in tracker_list if x.no_losses <= max_age]

    return img


def check_tracker_settings(path: str, max_age: int, skip_frame: int) -> None:
    """Stop if no track could live until the next detection.

    `skip_frame` frames pass without a detection, and a track is deleted once it
    has gone more than `max_age` frames without one.

    Args:
        path (str): The config file, for the message.
        max_age (int): The `max_age` of the tracker.
        skip_frame (int): The `skip_frame` of the tracker.
    """
    if skip_frame > max_age:
        raise SystemExit(
            f"{path}: skip_frame is {skip_frame} and max_age is {max_age}, so every "
            "track would be deleted before the next detection. Set max_age to at "
            "least skip_frame, or lower skip_frame."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--infer_cfg", type=str, default="inference.yaml", help="inference config file"
    )

    args = parser.parse_args()

    opt = args.infer_cfg
    with open(opt) as config:
        opt = yaml.safe_load(config)

    check_tracker_settings(
        args.infer_cfg, opt["tracker"]["max_age"], opt["tracker"]["skip_frame"]
    )

    frame_count = 0
    tracker_list = []

    track_ids = itertools.count()

    colors = [
        (255, 255, 0),
        (0, 255, 255),
        (241, 101, 72),
        (128, 128, 0),
        (128, 0, 128),
        (0, 0, 255),
        (128, 0, 128),
        (128, 0, 0),
        (128, 0, 128),
        (255, 0, 255),
    ]

    class_names = (
        "pedestrian",
        "rider",
        "car",
        "truck",
        "bus",
        "train",
        "motorcycle",
        "bicycle",
        "traffic light",
        "traffic sign",
    )

    detector = Detector(
        checkpoint_path=opt["detector"]["checkpoint_path"],
        model_config_path=opt["detector"]["config"],
        score_thr=opt["detector"]["score_thr"],
        class_names=class_names,
    )

    save_video = opt["save_video"]
    save_video_path = opt["save_video_path"]
    cap = cv2.VideoCapture(opt["input_video"])

    if save_video:
        frame_width = int(cap.get(3))
        frame_height = int(cap.get(4))
        size = (frame_width, frame_height)
        result = cv2.VideoWriter(
            save_video_path, cv2.VideoWriter_fourcc(*"mp4v"), 30, size
        )

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        st = time.time()
        image = process_frame(
            img=frame,
            detector=detector,
            frame_count=frame_count,
            max_age=opt["tracker"]["max_age"],
            min_hits=opt["tracker"]["min_hits"],
            tracker_list=tracker_list,
            track_ids=track_ids,
            colors=colors,
            num_skip_frame=opt["tracker"]["skip_frame"],
            iou_thr=opt["tracker"]["iou_thr"],
        )
        end = time.time()
        print("process time: ", 1000 * (end - st))
        frame_count += 1

        if save_video:
            result.write(image)

    cap.release()

    if save_video:
        result.release()
