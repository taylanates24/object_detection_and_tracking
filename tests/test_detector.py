import importlib
import sys
import types
from collections.abc import Callable, Iterator

import numpy as np
import pytest

STUBBED = ("mmdet2trt", "mmdet2trt.apis", "mmdet", "mmdet.apis")


@pytest.fixture
def detect(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable]:
    """Run the post-processing of `Detector` on a given raw model output."""
    for name in STUBBED:
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    raw: dict = {}
    model = types.SimpleNamespace()
    sys.modules["mmdet2trt.apis"].create_wrap_detector = lambda *args: model
    sys.modules["mmdet.apis"].inference_detector = lambda *args: raw["result"]
    monkeypatch.delitem(sys.modules, "detector", raising=False)
    module = importlib.import_module("detector")

    def run(per_class: list, score_thr: float) -> tuple:
        # mmdet returns one (N, 5) array per class: x1, y1, x2, y2, score
        raw["result"] = [np.array(c, np.float32).reshape(-1, 5) for c in per_class]
        return module.Detector(score_thr=score_thr).detect_image(None)

    yield run
    sys.modules.pop("detector", None)


def test_boxes_become_y_first_and_keep_their_class(detect: Callable) -> None:
    boxes, labels, _ = detect([[], [[1, 2, 3, 4, 0.9]]], 0.4)
    assert [box.tolist() for box in boxes] == [[2, 1, 4, 3]]
    assert labels.tolist() == [1]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="the scores are not filtered together with the boxes",
)
def test_scores_stay_with_their_boxes(detect: Callable) -> None:
    boxes, _, scores = detect([[[0, 0, 5, 5, 0.25]], [[1, 2, 3, 4, 0.75]]], 0.4)
    assert len(boxes) == 1
    assert scores.tolist() == [0.75]


@pytest.mark.xfail(
    strict=True,
    raises=UnboundLocalError,
    reason="a threshold of 0 leaves the scores undefined",
)
def test_zero_threshold_keeps_every_box(detect: Callable) -> None:
    boxes, _, scores = detect([[[0, 0, 5, 5, 0.25]]], 0)
    assert len(boxes) == len(scores) == 1
