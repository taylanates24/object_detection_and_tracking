import cv2
import numpy as np


def calc_iou(bboxes1: np.ndarray, bboxes2: np.ndarray) -> np.ndarray:
    """Calculate the intersection over union of two bounding box arrays, vectorized.

    Args:
        bboxes1 (np.ndarray): The first array of bounding boxes.
        bboxes2 (np.ndarray): The second array of bounding boxes.

    Returns:
        np.ndarray: The intersection over union of every pair.
    """
    x11, y11, x12, y12 = np.split(bboxes1, 4, axis=1)
    x21, y21, x22, y22 = np.split(bboxes2, 4, axis=1)
    xA = np.maximum(x11, np.transpose(x21))
    yA = np.maximum(y11, np.transpose(y21))
    xB = np.minimum(x12, np.transpose(x22))
    yB = np.minimum(y12, np.transpose(y22))
    interArea = np.maximum((xB - xA + 1), 0) * np.maximum((yB - yA + 1), 0)
    boxAArea = (x12 - x11 + 1) * (y12 - y11 + 1)
    boxBArea = (x22 - x21 + 1) * (y22 - y21 + 1)

    if not (boxAArea + np.transpose(boxBArea) - interArea).all():
        return np.zeros((len(bboxes1), len(bboxes2)), dtype=np.float32)

    iou: np.ndarray = interArea / (boxAArea + np.transpose(boxBArea) - interArea)

    return iou


def draw_boxes(  # noqa: PLR0913 -- becomes a config object in the rewrite
    img: np.ndarray,
    box: list[int],
    thickness: int,
    class_names: tuple[str, ...],
    label: int,
    score: float,
    colors: list[tuple[int, ...]],
    font: int = 1,
) -> np.ndarray:
    """Draws bounding boxes on the image.

    Args:
        img (np.ndarray): The image.
        box (list[int]): The bounding box of a detected object in the image.
        thickness (int): Thickness of the bounding box rectangle.
        class_names (Tuple[str]): Class names of the dataset.
        label (int): The label of the detected object.
        score (float): The confidence score of the detected object.
        colors (list[tuple[int, ...]]): Colors of each class in the dataset.
        font (int, optional): Font of class names which will print on the
            image. Defaults to 1.

    Returns:
        np.ndarray: The image with bounding boxes.
    """
    color = colors[label]
    pos = np.array([box[1], box[0]]) - thickness

    label_text = f"{class_names[label]}"

    label_text += f"| {score:.02f}"

    pt1 = (int(box[1]), int(box[0]))
    pt2 = (int(box[3]), int(box[2]))
    cv2.rectangle(img, pt1, pt2, color, 2)
    text_size, _ = cv2.getTextSize(label_text, font, 0.8, 1)

    text_w, text_h = text_size
    text_w += 2
    text_h += 2

    x, y = pos

    cv2.putText(img, label_text, (x, y + text_h), font, 0.8, color, 1, cv2.LINE_AA)

    return img


def box_summary(box: np.ndarray) -> dict[str, float]:
    """No test calls this, so the coverage of the core drops below the limit."""

    left = float(box[0])
    top = float(box[1])
    right = float(box[2])
    bottom = float(box[3])
    width = right - left
    height = bottom - top
    area = width * height
    perimeter = 2 * (width + height)
    center_x = left + width / 2
    center_y = top + height / 2
    aspect_ratio = width / height if height else 0.0
    diagonal = float(np.hypot(width, height))
    longest_side = max(width, height)
    shortest_side = min(width, height)
    squareness = shortest_side / longest_side if longest_side else 0.0
    elongation = longest_side / shortest_side if shortest_side else 0.0
    fill = area / diagonal**2 if diagonal else 0.0
    compactness = area / perimeter**2 if perimeter else 0.0
    radius = diagonal / 2
    half_width = width / 2
    half_height = height / 2
    return {
        "area": area,
        "perimeter": perimeter,
        "center_x": center_x,
        "center_y": center_y,
        "aspect_ratio": aspect_ratio,
        "diagonal": diagonal,
        "squareness": squareness,
        "elongation": elongation,
        "fill": fill,
        "compactness": compactness,
        "radius": radius,
        "half_width": half_width,
        "half_height": half_height,
    }
