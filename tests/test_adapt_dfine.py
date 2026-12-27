"""`export/adapt_dfine.py` on a small graph that ends as the export of D-FINE does."""

from pathlib import Path

import numpy as np
import pytest
import yaml

pytest.importorskip("onnx")

import onnx  # noqa: E402
import onnxruntime  # noqa: E402
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from export import adapt_dfine  # noqa: E402

HEIGHT, WIDTH = 32, 64
QUERIES, CLASSES, BEST = 3, 2, 4
UNIT = np.array(
    [[[0.0, 0.25, 0.5, 1.0], [0.1, 0.2, 0.3, 0.4], [0.5, 0.5, 1.0, 1.0]]], np.float32
)
LOGITS = np.array([[[2.0, -1.0], [0.0, 3.0], [-4.0, 1.0]]], np.float32)
MODEL = {
    "classes": ["car", "bus"],
    "height": HEIGHT,
    "width": WIDTH,
    "resize": "stretch",
    "resampling": "pil",
    "pad_value": None,
    "channels": "rgb",
    "divide_by": 255,
    "nms_iou": None,
}


def _initializers() -> list[onnx.TensorProto]:
    values = {
        "unit": UNIT,
        "logits": LOGITS,
        "batch_queries": np.array([1, QUERIES * CLASSES]),
        "best": np.array([BEST]),
        "classes": np.array(CLASSES),
        "row_shape": np.array([1, BEST, 1]),
        "four": np.array([1, 1, 4]),
        "twice": np.array([1, 2]),
        "one": np.array([1]),
    }
    return [numpy_helper.from_array(value, name) for name, value in values.items()]


def _nodes() -> list[onnx.NodeProto]:
    """A sum of the images, then the choice of the best pairs as D-FINE makes it."""
    node = helper.make_node
    axes = numpy_helper.from_array(np.array([1, 2, 3]))
    return [
        # zero for a black image, so the logits are LOGITS plus the mean of the image
        node("Constant", [], ["axes"], value=axes),
        node("ReduceSum", ["images", "axes"], ["sum"], keepdims=0),
        node("Add", ["logits", "sum"], ["shifted"]),
        node("Sigmoid", ["shifted"], ["probability"]),
        node("Flatten", ["probability"], ["flat"], axis=1),
        node("TopK", ["flat", "best"], ["scores", "index"]),
        node("Div", ["index", "classes"], ["query"]),
        node("Mod", ["index", "classes"], ["labels"]),
        # the boxes times [width, height, width, height] of the original image
        node("Tile", ["orig_target_sizes", "twice"], ["sizes"]),
        node("Unsqueeze", ["sizes", "one"], ["per_box"]),
        node("Cast", ["per_box"], ["float_sizes"], to=TensorProto.FLOAT),
        node("Mul", ["unit", "float_sizes"], ["scaled"]),
        node("Reshape", ["query", "row_shape"], ["rows"]),
        node("Tile", ["rows", "four"], ["picked"]),
        node("GatherElements", ["scaled", "picked"], ["boxes"], axis=1),
    ]


def _export(path: Path, nodes: list[onnx.NodeProto] | None = None) -> str:
    """Write a model with the inputs and the outputs of the export of D-FINE."""
    info = helper.make_tensor_value_info
    graph = helper.make_graph(
        nodes or _nodes(),
        "dfine",
        [
            info("images", TensorProto.FLOAT, ["N", 3, HEIGHT, WIDTH]),
            info("orig_target_sizes", TensorProto.INT64, ["N", 2]),
        ],
        [
            info("labels", TensorProto.INT64, ["N", BEST]),
            info("boxes", TensorProto.FLOAT, ["N", BEST, 4]),
            info("scores", TensorProto.FLOAT, ["N", BEST]),
        ],
        _initializers(),
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, path)
    return str(path)


def _adapt(folder: Path, **changes: object) -> str:
    """Run the command on the small export and return the path of the new model."""
    definition = folder / "model.yaml"
    definition.write_text(yaml.safe_dump({**MODEL, **changes}))
    output = str(folder / "adapted.onnx")
    adapt_dfine.main(
        ["--input", _export(folder / "export.onnx"), "--output", output]
        + ["--model", str(definition)]
    )
    return output


def test_every_box_comes_out_in_input_pixels_with_every_score(tmp_path: Path) -> None:
    session = onnxruntime.InferenceSession(
        _adapt(tmp_path), providers=["CPUExecutionProvider"]
    )
    black = np.zeros((1, 3, HEIGHT, WIDTH), np.float32)

    boxes, scores = session.run(["boxes", "scores"], {"images": black})

    assert [one.name for one in session.get_inputs()] == ["images"]
    assert [one.shape for one in session.get_outputs()] == [
        [1, QUERIES, 4],
        [1, QUERIES, CLASSES],
    ]
    np.testing.assert_allclose(boxes, UNIT * [WIDTH, HEIGHT, WIDTH, HEIGHT])
    np.testing.assert_allclose(scores, 1 / (1 + np.exp(-LOGITS)), rtol=1e-5)


def test_the_axes_of_a_sum_are_an_initializer(tmp_path: Path) -> None:
    graph = onnx.load(_adapt(tmp_path)).graph

    assert "axes" in [one.name for one in graph.initializer]
    assert "Constant" not in [node.op_type for node in graph.node]


def test_the_choice_of_the_best_pairs_is_gone(tmp_path: Path) -> None:
    graph = onnx.load(_adapt(tmp_path)).graph

    types = {node.op_type for node in graph.node}

    assert not types & {"TopK", "GatherElements", "Flatten", "Mod", "Tile"}


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"classes": ["car"]}, "has 2 classes and the model file names 1"),
        ({"width": 96}, "32 by 64 pixels .* says 32 by 96"),
    ],
)
def test_a_model_file_that_does_not_fit_the_export_stops(
    tmp_path: Path, changes: dict, message: str
) -> None:
    with pytest.raises(SystemExit, match=message):
        _adapt(tmp_path, **changes)


def test_a_model_without_images_is_refused() -> None:
    graph = helper.make_graph([], "other", [], [])

    with pytest.raises(SystemExit, match="no input `images`"):
        adapt_dfine.adapt(helper.make_model(graph), None)


def test_a_graph_that_ends_in_another_way_is_refused(tmp_path: Path) -> None:
    nodes = _nodes()
    top = next(node for node in nodes if node.op_type == "TopK")
    top.output[0] = "chosen"
    nodes.append(helper.make_node("Identity", ["chosen"], ["scores"]))
    graph = onnx.load(_export(tmp_path / "other.onnx", nodes)).graph

    with pytest.raises(SystemExit, match="scores does not come from a TopK"):
        adapt_dfine.find_outputs(graph)


def test_boxes_that_are_not_scaled_by_the_image_size_are_refused(
    tmp_path: Path,
) -> None:
    nodes = _nodes()
    scaled = next(node for node in nodes if node.output[0] == "scaled")
    scaled.input[1] = "unit"
    graph = onnx.load(_export(tmp_path / "other.onnx", nodes)).graph

    with pytest.raises(SystemExit, match="not orig_target_sizes times"):
        adapt_dfine.find_outputs(graph)
