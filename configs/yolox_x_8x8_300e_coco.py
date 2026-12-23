# Copied from mmdetection v2.28.1 (configs/yolox/yolox_x_8x8_300e_coco.py);
# only this header is added.
# Copyright 2018-2023 OpenMMLab. Apache License 2.0, see configs/LICENSE.

_base_ = './yolox_s_8x8_300e_coco.py'

# model settings
model = dict(
    backbone=dict(deepen_factor=1.33, widen_factor=1.25),
    neck=dict(
        in_channels=[320, 640, 1280], out_channels=320, num_csp_blocks=4),
    bbox_head=dict(in_channels=320, feat_channels=320))
