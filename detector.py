# The handling of the model output in `detect` is adapted from mmdetection
# v2.28.1 (mmdet/models/detectors/base.py and mmdet/core/visualization/image.py).
# Modified: the boxes are returned as y1, x1, y2, x2, with labels and scores.
# Copyright 2018-2023 OpenMMLab. Apache License 2.0, see configs/LICENSE.
import numpy as np
from mmdet.apis import inference_detector
from mmdet2trt.apis import create_wrap_detector

from tracking import Detections

BDD100K_CLASSES = (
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


class MmdetDetector:
    def __init__(
        self,
        checkpoint_path: str = (
            "/workspaces/detection_and_tracking/yolox_xl_epoch_329_32-2map_trt.pth"
        ),
        model_config_path: str = (
            "/workspaces/detection_and_tracking/yolox_x_8x8_300e_coco.py"
        ),
        device: str = "cuda:0",
        score_thr: float = 0.4,
        class_names: tuple[str, ...] = BDD100K_CLASSES,
    ) -> None:
        """The class in whic the object detection phase occurs.

        The TensorRT module runs in this class.

        Args:
            checkpoint_path (str, optional): The checkpoint path of TensorRT module.
            model_config_path (str, optional): The config path of the model.
            device (_type_, optional): The device where object detection
                occurs. Defaults to 'cuda:0'.
            score_thr (float, optional): The confidence threshold of the
                TensorRT module. Defaults to 0.4.
            class_names (tuple[str, ...]): The name of every label.
        """

        self.detector = create_wrap_detector(checkpoint_path, model_config_path, device)
        self.class_names = class_names
        self.score_thr = score_thr

    def detect(self, image: np.ndarray) -> Detections:
        """The function which detects the objects in an image.

        Args:
            image (np.ndarray): The input image.

        Returns:
            Detections: Boxes as y1, x1, y2, x2, confidence scores and labels.
        """
        result = inference_detector(self.detector, image)

        if isinstance(result, tuple):
            bbox_result, segm_result = result
            if isinstance(segm_result, tuple):
                segm_result = segm_result[0]  # ms rcnn

        else:
            bbox_result, segm_result = result, None

        bboxes = np.vstack(bbox_result)
        labels = [
            np.full(bbox.shape[0], i, dtype=np.int32)
            for i, bbox in enumerate(bbox_result)
        ]

        labels = np.concatenate(labels)

        assert bboxes is not None and bboxes.shape[1] == 5
        scores = bboxes[:, -1]
        if self.score_thr > 0:
            inds = scores > self.score_thr
            bboxes = bboxes[inds, :]
            labels = labels[inds]
            scores = scores[inds]

        bboxes = bboxes[:, :4]
        new_boxes = np.empty_like(bboxes)
        new_boxes[:, 0], new_boxes[:, 1], new_boxes[:, 2], new_boxes[:, 3] = (
            bboxes[:, 1],
            bboxes[:, 0],
            bboxes[:, 3],
            bboxes[:, 2],
        )

        return Detections(new_boxes, scores, labels)
