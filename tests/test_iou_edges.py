import numpy as np

from utils import calc_iou


def test_single_pixel_box_has_an_area_of_one() -> None:
    ten_by_ten = np.array([[0, 0, 9, 9]])
    one_pixel = np.array([[5, 5, 5, 5]])
    assert calc_iou(ten_by_ten, one_pixel).item() == 1 / 100


def test_boxes_apart_in_one_axis_do_not_overlap() -> None:
    box = np.array([[0, 0, 9, 9]])
    assert calc_iou(box, np.array([[0, 20, 9, 29]])).item() == 0
    assert calc_iou(box, np.array([[20, 0, 29, 9]])).item() == 0
