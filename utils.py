import cv2
import numpy as np


def draw_boxes(  # noqa: PLR0913 -- becomes a config object in the rewrite
    img: np.ndarray,
    box: list[float],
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
        box (list[float]): The bounding box of a detected object in the image.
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
    y1, x1, y2, x2 = (round(value) for value in box)  # OpenCV needs integers

    label_text = f"{class_names[label]}"

    label_text += f"| {score:.02f}"

    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    text_size, _ = cv2.getTextSize(label_text, font, 0.8, 1)

    text_w, text_h = text_size
    text_w += 2
    text_h += 2

    origin = (x1 - thickness, y1 - thickness + text_h)
    cv2.putText(img, label_text, origin, font, 0.8, color, 1, cv2.LINE_AA)

    return img
