"""Write an FP16 copy of an exported model, with NVIDIA ModelOpt AutoCast.

python -m export.to_fp16 --input model.onnx --output model_fp16.onnx \
    --model models/yolox_x.yaml --image frame.jpg

TensorRT 11 has no FP16 setting of its own: the precision is written in the model.
The inputs and outputs stay FP32, and so does the decoding of the boxes: above 512
pixels the step between two FP16 numbers is half a pixel.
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

from detection.model import read_model
from detection.preprocess import preprocess

# Where the walk back from `boxes` stops: the layers with weights, which gain from FP16
WEIGHTED = ("Conv",)


def box_nodes(graph: onnx.GraphProto) -> list[str]:
    """Return the names of the nodes between the last convolutions and `boxes`.

    These nodes turn the outputs of the network into pixels. The rule holds for the
    head of YOLOX; a model whose boxes pass other weighted layers needs its own.
    """
    producers = {output: node for node in graph.node for output in node.output}
    names: set[str] = set()
    values = ["boxes"]
    while values:
        node = producers.get(values.pop())
        if node is None or node.op_type in WEIGHTED or node.name in names:
            continue  # an input or a constant, the end of the walk, or seen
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
