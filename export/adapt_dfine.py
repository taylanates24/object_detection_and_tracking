"""Turn a D-FINE ONNX export into the inputs and outputs of the detector.

python -m export.adapt_dfine --input dfine.onnx --output model.onnx \
    --model models/dfine_s.yaml

The export of D-FINE takes `images` and `orig_target_sizes` and returns `labels`,
`boxes` and `scores` of the best pairs of a query and a class. The detector wants
every score of every box, so the graph is cut before that choice: `scores` are the
sigmoid of the logits, and `boxes` the boxes between 0 and 1 times the size of the
input, which is then the only input. Only the ONNX file is needed, no code of D-FINE.

D-FINE: Peng et al., "D-FINE: Redefine Regression Task in DETRs as Fine-grained
Distribution Refinement", https://arxiv.org/abs/2410.13842
"""

import argparse
from collections.abc import Sequence

import numpy as np
import onnx
import onnxruntime
from onnx import helper, numpy_helper

from motkit.detection.model import ModelSpec, read_model

SIZES = "orig_target_sizes"  # the input that the new model no longer has

Producers = dict[str, onnx.NodeProto]  # the node that gives each value


def _producers(graph: onnx.GraphProto) -> Producers:
    return {output: node for node in graph.node for output in node.output}


def _producer(producers: Producers, value: str, op_type: str) -> onnx.NodeProto:
    """Return the node that gives `value`, which has to be of the type `op_type`."""
    node = producers.get(value)
    if node is None or node.op_type != op_type:
        raise SystemExit(
            f"This is not an export of D-FINE as expected: {value} does not come "
            f"from a {op_type} node."
        )
    return node


def _needed(producers: Producers, values: Sequence[str]) -> set[str]:
    """Return every value that is used to compute `values`, these included."""
    seen: set[str] = set()
    left = list(values)
    while left:
        value = left.pop()
        if value in seen:
            continue
        seen.add(value)
        if value in producers:
            left.extend(producers[value].input)
    return seen


def find_outputs(graph: onnx.GraphProto) -> tuple[str, str]:
    """Return the values that hold all boxes, between 0 and 1, and all scores.

    The export ends with the choice of the best pairs: TopK of the flattened
    sigmoid of the logits gives `scores`, and GatherElements takes the chosen rows
    of the boxes, already multiplied by the size of the original image.
    """
    producers = _producers(graph)
    best = _producer(producers, "scores", "TopK")
    flat = _producer(producers, best.input[0], "Flatten")
    scores = _producer(producers, flat.input[0], "Sigmoid").output[0]
    chosen = _producer(producers, "boxes", "GatherElements")
    scaled = _producer(producers, chosen.input[0], "Mul")
    unit = [one for one in scaled.input if SIZES not in _needed(producers, [one])]
    if len(unit) != 1:
        raise SystemExit(
            f"This is not an export of D-FINE as expected: the boxes are not {SIZES} "
            "times boxes between 0 and 1."
        )
    return unit[0], scores


def _axes_as_initializers(nodes: list[onnx.NodeProto]) -> list[onnx.TensorProto]:
    """Take out the constants that are axes of a ReduceSum and return their values.

    TensorRT reads these axes from an initializer only.
    """
    axes = {
        node.input[1]
        for node in nodes
        if node.op_type == "ReduceSum" and len(node.input) > 1
    }
    constants = [
        node for node in nodes if node.op_type == "Constant" and node.output[0] in axes
    ]
    initializers = []
    for node in constants:
        value = numpy_helper.to_array(node.attribute[0].t)
        initializers.append(numpy_helper.from_array(value, node.output[0]))
        nodes.remove(node)
    return initializers


def _cut_graph(graph: onnx.GraphProto, height: int, width: int) -> onnx.GraphProto:
    """Return the graph from `images` of one picture to all boxes and scores.

    The shapes of the outputs are left open.
    """
    unit, scores = find_outputs(graph)
    size = numpy_helper.from_array(
        np.array([width, height, width, height], np.float32), "boxes_input_size"
    )
    last = [
        helper.make_node("Mul", [unit, size.name], ["boxes"], name="boxes_in_pixels"),
        helper.make_node("Identity", [scores], ["scores"], name="all_scores"),
    ]
    needed = _needed(_producers(graph), [unit, scores])
    if SIZES in needed:
        raise SystemExit(f"The boxes or the scores still depend on {SIZES}.")
    nodes = [node for node in graph.node if needed.intersection(node.output)]
    nodes += last
    initializers = [one for one in graph.initializer if one.name in needed]
    initializers += [size, *_axes_as_initializers(nodes)]
    floats = onnx.TensorProto.FLOAT
    return helper.make_graph(
        nodes,
        graph.name,
        [helper.make_tensor_value_info("images", floats, [1, 3, height, width])],
        [
            helper.make_tensor_value_info(name, floats, None)
            for name in ("boxes", "scores")
        ],
        initializers,
    )


def _output_shapes(model: onnx.ModelProto, height: int, width: int) -> list[list[int]]:
    """Run the model once on a black image and return the shapes of its outputs."""
    session = onnxruntime.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    black = np.zeros((1, 3, height, width), np.float32)
    return [one.shape for one in session.run(["boxes", "scores"], {"images": black})]


def adapt(model: onnx.ModelProto, spec: ModelSpec) -> onnx.ModelProto:
    """Make the model of the detector from the export of D-FINE.

    Args:
        model: The export, with `images` (N, 3, height, width) and
            `orig_target_sizes` as inputs.
        spec: The definition file of the model; its input size and the number of
            its classes have to be those of the export.

    Returns:
        A model with `images` (1, 3, height, width) in and `boxes` (1, n, 4), x1,
        y1, x2, y2 in input pixels, and `scores` (1, n, classes) out.
    """
    images = next((one for one in model.graph.input if one.name == "images"), None)
    if images is None:
        raise SystemExit("This is not an export of D-FINE: it has no input `images`.")
    sides = [side.dim_value for side in images.type.tensor_type.shape.dim[2:]]
    if sides != [spec.height, spec.width]:
        raise SystemExit(
            f"The export takes images of {sides[0]} by {sides[1]} pixels (height by "
            f"width) and the model file says {spec.height} by {spec.width}."
        )
    adapted = helper.make_model(
        _cut_graph(model.graph, spec.height, spec.width),
        opset_imports=model.opset_import,
        ir_version=model.ir_version,
    )
    boxes, scores = _output_shapes(adapted, spec.height, spec.width)
    if scores[-1] != len(spec.classes):
        raise SystemExit(
            f"The export has {scores[-1]} classes and the model file names "
            f"{len(spec.classes)}."
        )
    for output, shape in zip(adapted.graph.output, (boxes, scores), strict=True):
        for side in shape:
            output.type.tensor_type.shape.dim.add().dim_value = side
    onnx.checker.check_model(adapted, full_check=True)
    return adapted


def main(arguments: Sequence[str] | None = None) -> None:
    """Run the change with the arguments of the command line."""
    parser = argparse.ArgumentParser(
        description="Turn a D-FINE export into the inputs and outputs of the detector."
    )
    parser.add_argument("--input", required=True, help="the export of D-FINE")
    parser.add_argument("--output", required=True, help="the .onnx file to write")
    parser.add_argument("--model", required=True, help="the definition file of it")
    options = parser.parse_args(arguments)
    model = adapt(onnx.load(options.input), read_model(options.model))
    onnx.save(model, options.output)


if __name__ == "__main__":
    main()
