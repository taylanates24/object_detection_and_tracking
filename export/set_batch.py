"""Give an adapted model a fixed batch of N images, for the C++ version.

    python -m export.set_batch --input model.onnx --output model_b4.onnx --batch 4

Only the shapes of the inputs and outputs change; the nodes and the weights stay. The
model is run once on black images: one whose graph holds a batch of 1 is refused. Make
the FP16 copy first and set its batch then, so that the same layers are in FP16 for
every batch.
"""

import argparse
from collections.abc import Sequence

import numpy as np
import onnx
import onnxruntime

INPUT = (
    "images"  # the tensors of a detector, as motkit/detection/trt_engine.py names them
)
OUTPUTS = ("boxes", "scores")


def _sides(value: onnx.ValueInfoProto) -> list[int]:
    return [side.dim_value for side in value.type.tensor_type.shape.dim]


def _check_source(model: onnx.ModelProto) -> None:
    """Stop unless the model takes and gives one image, in tensors of fixed shapes."""
    names = [one.name for one in model.graph.input]
    outputs = sorted(one.name for one in model.graph.output)
    if names != [INPUT] or outputs != sorted(OUTPUTS):
        raise SystemExit(
            f"The model takes {', '.join(names)} and gives {', '.join(outputs)}; it "
            f"must take {INPUT} and give {' and '.join(OUTPUTS)}."
        )
    for value in (*model.graph.input, *model.graph.output):
        sides = _sides(value)
        if not sides or sides[0] != 1 or min(sides) < 1:
            raise SystemExit(
                f"{value.name} has the shape {sides}. It must be fixed, for one image."
            )


def _run(model: onnx.ModelProto) -> list[list[int]]:
    """Run the model on black images and return the shapes of its outputs."""
    options = onnxruntime.SessionOptions()
    options.log_severity_level = 4  # a failed run is reported below
    black = np.zeros(_sides(model.graph.input[0]), np.float32)
    try:
        session = onnxruntime.InferenceSession(
            model.SerializeToString(), options, providers=["CPUExecutionProvider"]
        )
        results = session.run([one.name for one in model.graph.output], {INPUT: black})
    except Exception as error:  # ONNX Runtime has its own errors
        raise SystemExit(
            f"The model does not run with a batch of {len(black)}: {error}"
        ) from error
    return [list(one.shape) for one in results]


def set_batch(model: onnx.ModelProto, batch: int) -> onnx.ModelProto:
    """Return a copy of the model whose inputs and outputs hold `batch` images.

    Args:
        model: A model of the detector, for one image, as `export.adapt_dfine` or
            `export.to_fp16` writes it.
        batch: The number of images of one run, at least 1.
    """
    if batch < 1:
        raise SystemExit(f"A batch has at least 1 image, not {batch}.")
    _check_source(model)
    changed = onnx.ModelProto()
    changed.CopyFrom(model)
    for value in (*changed.graph.input, *changed.graph.output):
        value.type.tensor_type.shape.dim[0].dim_value = batch
    del changed.graph.value_info[:]  # the shapes of a batch of 1
    for output, shape in zip(changed.graph.output, _run(changed), strict=True):
        if shape != _sides(output):
            raise SystemExit(
                f"With a batch of {batch}, {output.name} has the shape {shape} and "
                f"not {_sides(output)}: the graph holds a batch of 1."
            )
    onnx.checker.check_model(changed, full_check=True)
    return changed


def main(arguments: Sequence[str] | None = None) -> None:
    """Run the change with the arguments of the command line."""
    parser = argparse.ArgumentParser(description="Set the batch of a detector model.")
    parser.add_argument("--input", required=True, help="the model of one image")
    parser.add_argument("--output", required=True, help="the .onnx file to write")
    parser.add_argument("--batch", required=True, type=int, help="images of a run")
    options = parser.parse_args(arguments)
    onnx.save(set_batch(onnx.load(options.input), options.batch), options.output)


if __name__ == "__main__":
    main()
