"""Write an FP16 copy of an exported model, with NVIDIA ModelOpt AutoCast.

python -m export.to_fp16 --input model.onnx --output model_fp16.onnx \
    --model models/yolox_x.yaml --image frame.jpg

TensorRT 11 has no FP16 setting of its own: the precision is written in the model.
The inputs and outputs stay FP32, and so does what computes coordinates, the decoding
of the boxes and of the places where a GridSample reads: above 512 pixels the step
between two FP16 numbers is half a pixel.
"""

import argparse
import re
import tempfile
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import onnx
from modelopt.onnx.autocast import convert_to_mixed_precision
from onnx import numpy_helper

from motkit.detection.model import read_model
from motkit.detection.preprocess import preprocess

Shapes = dict[str, list[int]]  # of the values that are constants of the model


def _constant_shapes(graph: onnx.GraphProto) -> Shapes:
    """Return the shape of every initializer and Constant, and of copies of them."""
    shapes = {one.name: list(one.dims) for one in graph.initializer}
    for node in graph.node:  # a graph lists a node after the ones it reads from
        if node.op_type == "Constant" and node.attribute[0].name == "value":
            value = numpy_helper.to_array(node.attribute[0].t)
            shapes[node.output[0]] = list(value.shape)
        elif node.op_type == "Identity" and node.input[0] in shapes:
            shapes[node.output[0]] = shapes[node.input[0]]
    return shapes


def _has_weights(node: onnx.NodeProto, constants: Shapes) -> bool:
    """Whether a node is a layer with weights: these gain from FP16.

    A linear layer is a MatMul or a Gemm with a constant matrix. A product with a
    constant vector, such as the expectation over the bins of a distribution, is
    part of the decoding.
    """
    if node.op_type == "Conv":
        return True
    if node.op_type not in ("MatMul", "Gemm"):
        return False
    shapes = [constants[value] for value in node.input if value in constants]
    return any(len(shape) == 2 and min(shape) > 1 for shape in shapes)


def box_nodes(graph: onnx.GraphProto) -> list[str]:
    """Return the names of the nodes that compute coordinates.

    These are the nodes between the last layers with weights and `boxes`, which turn
    the outputs of the network into pixels, and in the same way the ones that give a
    GridSample the places to read. The rule holds for the head of YOLOX and for the
    decoder of D-FINE.
    """
    producers = {output: node for node in graph.node for output in node.output}
    constants = _constant_shapes(graph)
    names: set[str] = set()
    values = ["boxes"]
    values += [node.input[1] for node in graph.node if node.op_type == "GridSample"]
    while values:
        node = producers.get(values.pop())
        if node is None or node.name in names or _has_weights(node, constants):
            continue  # an input or a constant, seen, or the end of the walk
        names.add(node.name)
        values.extend(node.input)
    return sorted(names)


def to_fp16(input_path: str, output_path: str, images: np.ndarray) -> None:
    """Convert the model at `input_path` and write it to `output_path`.

    Args:
        input_path: The FP32 model.
        output_path: Where the FP16 model is written.
        images: One input of the model, from a real picture. AutoCast runs the FP32
            model on it to find the values that FP16 cannot hold.
    """
    graph = onnx.load(input_path, load_external_data=False).graph
    keep = [re.escape(name) + "$" for name in box_nodes(graph)]
    with tempfile.TemporaryDirectory() as folder:
        sample = str(Path(folder) / "sample.npz")
        np.savez(sample, images=images)
        model = convert_to_mixed_precision(
            input_path,
            low_precision_type="fp16",
            nodes_to_exclude=keep,
            keep_io_types=True,
            calibration_data=sample,
        )
    onnx.save(model, output_path)


def main(arguments: Sequence[str] | None = None) -> None:
    """Run the conversion with the arguments of the command line."""
    parser = argparse.ArgumentParser(description="Write an FP16 copy of a model.")
    parser.add_argument("--input", required=True, help="the FP32 .onnx file")
    parser.add_argument("--output", required=True, help="the .onnx file to write")
    parser.add_argument("--model", required=True, help="the definition file of it")
    parser.add_argument(
        "--image", required=True, help="a picture like those the model will see"
    )
    options = parser.parse_args(arguments)
    image = cv2.imread(options.image)
    if image is None:
        parser.error(f"cannot read the image {options.image}")
    images, _ = preprocess(image, read_model(options.model))
    to_fp16(options.input, options.output, images)


if __name__ == "__main__":
    main()
