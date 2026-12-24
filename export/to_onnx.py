"""Export a YOLOX checkpoint to ONNX.

python -m export.to_onnx --checkpoint model.pth --output model.onnx

Every exported model takes `images` (1, 3, height, width) and returns `boxes`
(1, n, 4), x1, y1, x2, y2 in input pixels, and `scores` (1, n, classes). The boxes
are decoded in the model; the detector does not need to know which model it runs.
"""

import argparse
from collections.abc import Sequence

import torch
from torch import nn

from export.yolox import load_checkpoint

OPSET = 20
INPUT = "images"
OUTPUTS = ["boxes", "scores"]


def export_onnx(network: nn.Module, path: str, height: int, width: int) -> None:
    """Write a network with `images` in and `boxes` and `scores` out to `path`.

    The input size is fixed in the file.
    """
    example = torch.zeros(1, 3, height, width)
    program = torch.onnx.export(
        network.eval(),
        (example,),
        dynamo=True,
        input_names=[INPUT],
        output_names=OUTPUTS,
        opset_version=OPSET,
        verbose=False,
    )
    assert program is not None  # always returned by the dynamo exporter
    program.save(path)


def main(arguments: Sequence[str] | None = None) -> None:
    """Run the export with the arguments of the command line."""
    parser = argparse.ArgumentParser(description="Export a YOLOX checkpoint to ONNX.")
    parser.add_argument("--checkpoint", required=True, help="the .pth file to read")
    parser.add_argument("--output", required=True, help="the .onnx file to write")
    parser.add_argument(
        "--height", type=int, default=640, help="of the model input, pixels"
    )
    parser.add_argument(
        "--width", type=int, default=640, help="of the model input, pixels"
    )
    options = parser.parse_args(arguments)
    for side in (options.height, options.width):
        if side <= 0 or side % 32:
            parser.error("--height and --width must be multiples of 32")
    network = load_checkpoint(options.checkpoint)
    export_onnx(network, options.output, options.height, options.width)


if __name__ == "__main__":
    main()
