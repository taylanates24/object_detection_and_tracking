"""The FP16 copy of a model; needs PyTorch, ONNX and ModelOpt."""

from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")

import onnx  # noqa: E402
import onnxruntime  # noqa: E402
from onnx import helper, numpy_helper  # noqa: E402

from export import to_fp16  # noqa: E402
from export.to_onnx import export_onnx  # noqa: E402
from export.yolox import Yolox  # noqa: E402

FLOAT, FLOAT16 = onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16
MODEL = {
    "classes": ["car", "bus", "train"],
    "height": 64,
    "width": 96,
    "resize": "letterbox",
    "pad_value": 114,
    "channels": "bgr",
    "divide_by": 1,
    "nms_iou": 0.65,
    "resampling": "cv2",
}


@pytest.fixture(scope="module")
def models(tmp_path_factory: pytest.TempPathFactory) -> tuple[str, str]:
    """A small FP32 model and its FP16 copy, made with the command.

    Its boxes are small, so AutoCast on its own would turn their decoding to FP16.
    """
    folder: Path = tmp_path_factory.mktemp("fp16")
    full, half = str(folder / "full.onnx"), str(folder / "half.onnx")
    image, model = str(folder / "frame.png"), str(folder / "model.yaml")
    torch.manual_seed(0)
    export_onnx(Yolox(3, width=8, depth=1), full, height=64, width=96)
    cv2.imwrite(image, np.random.default_rng(0).integers(0, 255, (48, 80, 3)))
    Path(model).write_text(yaml.safe_dump(MODEL))
    to_fp16.main(
        ["--input", full, "--output", half, "--model", model, "--image", image]
    )
    return full, half


def _types(path: str) -> dict[str, int]:
    """The element type of every value of a model."""
    graph = onnx.shape_inference.infer_shapes(onnx.load(path)).graph
    values = [*graph.input, *graph.output, *graph.value_info]
    types = {value.name: value.type.tensor_type.elem_type for value in values}
    types.update({weights.name: weights.data_type for weights in graph.initializer})
    return types


def test_the_weights_are_fp16_and_the_inputs_and_outputs_fp32(
    models: tuple[str, str],
) -> None:
    types = _types(models[1])
    graph = onnx.load(models[1]).graph

    assert [types[name] for name in ("images", "boxes", "scores")] == [FLOAT] * 3
    weights = [types[node.input[1]] for node in graph.node if node.op_type == "Conv"]
    assert weights
    assert set(weights) == {FLOAT16}


def test_the_boxes_are_decoded_in_fp32(models: tuple[str, str]) -> None:
    full, half = models
    decoding = set(to_fp16.box_nodes(onnx.load(full).graph))
    types = _types(half)

    nodes = [node for node in onnx.load(half).graph.node if node.name in decoding]

    assert {node.op_type for node in nodes} >= {"Add", "Mul", "Exp", "Sub"}
    values = [value for node in nodes for value in (*node.input, *node.output)]
    assert FLOAT16 not in {types.get(value) for value in values if value}


def test_the_copy_gives_nearly_the_same_boxes_and_scores(
    models: tuple[str, str],
) -> None:
    images = np.random.default_rng(1).uniform(0, 255, (1, 3, 64, 96))
    results = []
    for path in models:
        session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
        results.append(
            session.run(["boxes", "scores"], {"images": images.astype(np.float32)})
        )

    (boxes, scores), (found_boxes, found_scores) = results
    np.testing.assert_allclose(found_boxes, boxes, rtol=0, atol=0.5)
    np.testing.assert_allclose(found_scores, scores, rtol=0, atol=0.005)


def _decoder() -> onnx.GraphProto:
    """The end of a detection transformer, as far as the walk back reads it.

    Features go through a linear layer to reference points, which say where to
    sample; a linear layer and the expectation over its bins give the boxes.
    """
    node = helper.make_node
    weights = [
        numpy_helper.from_array(np.zeros((4, 4), np.float32), "layer_weights"),
        numpy_helper.from_array(np.zeros((4, 1), np.float32), "bins"),
    ]
    nodes = [
        node("Identity", ["layer_weights"], ["shared_weights"], name="copy"),
        node("MatMul", ["features", "shared_weights"], ["hidden"], name="layer"),
        node("Sigmoid", ["hidden"], ["points"], name="points"),
        node("Add", ["points", "points"], ["grid"], name="grid"),
        node("GridSample", ["images", "grid"], ["sampled"], name="sample"),
        node("MatMul", ["sampled", "shared_weights"], ["logits"], name="head"),
        node("Softmax", ["logits"], ["probability"], name="softmax"),
        node("MatMul", ["probability", "bins"], ["distance"], name="expectation"),
        node("Add", ["distance", "points"], ["boxes"], name="decode"),
    ]
    return helper.make_graph(nodes, "decoder", [], [], weights)


def test_coordinates_are_kept_and_layers_with_weights_are_not() -> None:
    names = to_fp16.box_nodes(_decoder())

    # the sampling places and the decoding, up to the linear layers
    assert names == ["decode", "expectation", "grid", "points", "softmax"]


def test_a_picture_that_cannot_be_read_stops(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        to_fp16.main(
            ["--input", "a", "--output", "b", "--model", "c"]
            + ["--image", str(tmp_path / "none.png")]
        )
