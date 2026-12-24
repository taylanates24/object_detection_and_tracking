"""The ONNX export; needs PyTorch and ONNX."""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import onnx  # noqa: E402
import onnxruntime  # noqa: E402

from export import to_onnx  # noqa: E402
from export.yolox import Yolox  # noqa: E402


def _run(path: str, images: np.ndarray) -> list[np.ndarray]:
    session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
    return session.run(["boxes", "scores"], {"images": images})


def test_the_exported_model_gives_the_boxes_and_scores_of_the_network(
    tmp_path: Path,
) -> None:
    torch.manual_seed(0)
    network = Yolox(3, width=8, depth=1).eval()
    path = str(tmp_path / "model.onnx")
    images = torch.rand(1, 3, 64, 96) * 255  # wider than high

    to_onnx.export_onnx(network, path, height=64, width=96)

    with torch.inference_mode():
        boxes, scores = network(images)
    found_boxes, found_scores = _run(path, images.numpy())
    onnx.checker.check_model(path)
    assert [value.name for value in onnx.load(path).graph.input] == ["images"]
    np.testing.assert_allclose(found_boxes, boxes.numpy(), rtol=0, atol=0.01)
    np.testing.assert_allclose(found_scores, scores.numpy(), rtol=0, atol=0.0001)


def test_the_command_exports_a_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint, output = str(tmp_path / "m.pth"), str(tmp_path / "m.onnx")
    network = Yolox(3, width=8, depth=1)
    torch.save({"state_dict": network.state_dict()}, checkpoint)
    load = to_onnx.load_checkpoint
    monkeypatch.setattr(to_onnx, "load_checkpoint", lambda path: load(path, 8, 1))

    to_onnx.main(
        ["--checkpoint", checkpoint, "--output", output, "--height", "32"]
        + ["--width", "64"]
    )

    shape = onnx.load(output).graph.input[0].type.tensor_type.shape
    assert [side.dim_value for side in shape.dim] == [1, 3, 32, 64]


def test_an_input_size_the_strides_do_not_divide_is_refused() -> None:
    with pytest.raises(SystemExit):
        to_onnx.main(["--checkpoint", "x", "--output", "y", "--height", "100"])
