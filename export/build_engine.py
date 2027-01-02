"""Build a TensorRT engine from an exported model, on an NVIDIA GPU.

python -m export.build_engine --input model.onnx --output model.engine

An engine runs only with the version of TensorRT that built it and on the kind of GPU
it was built on, so build it on the machine that runs it. The precision comes from the
model: the FP16 copy of `export.to_fp16` gives an FP16 engine.

By default TensorRT may run an FP32 layer in TF32, which rounds its inputs to less
precision. This is turned off, so that an FP32 engine computes what the FP32 model
says; `--tf32` leaves it on.
"""

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import tensorrt as trt

from motkit.detection.trt_engine import INPUT, OUTPUTS


def _check_interface(network: Any, path: str) -> None:
    """Stop unless the model has the tensors of a detector, with a fixed input."""
    inputs = [network.get_input(i) for i in range(network.num_inputs)]
    names = [tensor.name for tensor in inputs]
    outputs = [network.get_output(i).name for i in range(network.num_outputs)]
    if names != [INPUT] or sorted(outputs) != sorted(OUTPUTS):
        raise SystemExit(
            f"{path}: the model takes {', '.join(names)} and gives "
            f"{', '.join(outputs)}; it must take {INPUT} and give "
            f"{' and '.join(OUTPUTS)}."
        )
    shape = tuple(inputs[0].shape)
    if any(side < 1 for side in shape):
        raise SystemExit(
            f"{path}: {INPUT} has the shape {shape}. It must be fixed: export the "
            "model with a fixed size and a batch of 1; `export.set_batch` gives it "
            "another fixed batch."
        )


def build_engine(input_path: str, output_path: str, tf32: bool = False) -> None:
    """Build an engine of the model at `input_path` and write it to `output_path`.

    Args:
        input_path: The .onnx file.
        output_path: Where the engine is written.
        tf32: Let TensorRT run FP32 layers in TF32.
    """
    if not Path(input_path).is_file():
        raise SystemExit(f"{input_path}: there is no such file.")
    builder = trt.Builder(trt.Logger(trt.Logger.WARNING))
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, builder.logger)
    if not parser.parse_from_file(input_path):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise SystemExit("\n".join([f"TensorRT cannot read {input_path}:", *errors]))
    _check_interface(network, input_path)
    config = builder.create_builder_config()
    if not tf32:
        config.clear_flag(trt.BuilderFlag.TF32)
    engine = builder.build_serialized_network(network, config)
    if engine is None:
        raise SystemExit(
            f"TensorRT could not build an engine of {input_path}; its messages are "
            "above."
        )
    Path(output_path).write_bytes(engine)


def main(arguments: Sequence[str] | None = None) -> None:
    """Run the build with the arguments of the command line."""
    parser = argparse.ArgumentParser(description="Build a TensorRT engine of a model.")
    parser.add_argument("--input", required=True, help="the .onnx file")
    parser.add_argument("--output", required=True, help="the engine to write")
    parser.add_argument(
        "--tf32", action="store_true", help="let FP32 layers round to TF32"
    )
    options = parser.parse_args(arguments)
    build_engine(options.input, options.output, options.tf32)


if __name__ == "__main__":
    main()
