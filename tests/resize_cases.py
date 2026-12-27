"""The pictures that the two ways of preparing a model input are compared on."""

import numpy as np

# height, width of pictures that are resized to 640 by 640
SIZES = [
    (720, 1280),
    (1080, 1920),
    (1280, 720),  # portrait: the columns are resized first
    (1920, 1080),
    (640, 640),  # nothing to resize
    (640, 1280),
    (720, 640),
    (360, 480),  # enlarged
    (481, 853),  # odd numbers
    (719, 1279),
    (2160, 3840),
    (1, 500),
    (5000, 7),
    (700, 670),  # the two sides of the rule for the order of the passes
    (701, 670),
    (600, 100),
]


def noise(height: int, width: int, seed: int = 0) -> np.ndarray:
    """Return a picture of random pixels, the top third of them black or white."""
    generator = np.random.default_rng(seed)
    picture = generator.integers(0, 256, (height, width, 3), dtype=np.uint8)
    top = picture[: height // 3]
    top[...] = np.where(top > 127, 255, 0)
    return picture
