import numpy as np

from utils import draw_boxes


def test_box_and_label_are_drawn_at_the_box() -> None:
    image = np.zeros((100, 200, 3), np.uint8)
    color = [1, 2, 3]
    draw_boxes(image, [20, 60, 80, 160], 2, ("car",), 0, 0.5, [tuple(color)])
    assert image[50, 60].tolist() == color  # left edge
    assert image[80, 110].tolist() == color  # bottom edge
    assert image[24:40, 64:150].any()  # the label, inside the box
    assert not image[:15].any()
    assert not image[:, :50].any()
