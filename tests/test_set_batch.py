"""`export/set_batch.py` on small graphs with the tensors of a detector."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

import onnx  # noqa: E402
import onnxruntime  # noqa: E402
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from export import set_batch  # noqa: E402

SHAPE = [1, 3, 2, 4]


def _model(path: Path, rows: list[int], batch: int = 1) -> str:
    """A model whose boxes are the doubled images in rows of 4, as `rows` says."""
    node, info = helper.make_node, helper.make_tensor_value_info
    graph = helper.make_graph(
        [
            node("Add", ["images", "images"], ["doubled"]),
            node("Reshape", ["doubled", "rows"], ["boxes"]),
            node("Add", ["images", "one"], ["raised"]),
            node("Reshape", ["raised", "rows"], ["scores"]),
        ],
        "detector",
        [info("images", TensorProto.FLOAT, [batch, *SHAPE[1:]])],
        [info(name, TensorProto.FLOAT, [batch, 6, 4]) for name in ("boxes", "scores")],
        [
            numpy_helper.from_array(np.array(rows), "rows"),
            numpy_helper.from_array(np.array(1.0, np.float32), "one"),
        ],
    )
    opsets = [helper.make_opsetid("", 17)]
    onnx.save(helper.make_model(graph, opset_imports=opsets, ir_version=8), path)
    return str(path)


def _changed(tmp_path: Path, source: str, batch: int) -> str:
    target = str(tmp_path / "batch.onnx")
    set_batch.main(["--input", source, "--output", target, "--batch", str(batch)])
    return target


@pytest.mark.parametrize("batch", [1, 2, 5])
def test_every_image_of_a_batch_comes_out_as_alone(tmp_path: Path, batch: int) -> None:
    source = _model(tmp_path / "one.onnx", [0, -1, 4])
    images = np.random.default_rng(0).random((batch, *SHAPE[1:]), np.float32)

    session = onnxruntime.InferenceSession(
        _changed(tmp_path, source, batch), providers=["CPUExecutionProvider"]
    )
    boxes, scores = session.run(["boxes", "scores"], {"images": images})

    assert session.get_inputs()[0].shape == [batch, *SHAPE[1:]]
    assert [one.shape for one in session.get_outputs()] == [[batch, 6, 4]] * 2
    np.testing.assert_array_equal(boxes, (images * 2).reshape(batch, 6, 4))
    np.testing.assert_array_equal(scores, (images + 1).reshape(batch, 6, 4))


def test_a_graph_that_holds_a_batch_of_one_is_refused(tmp_path: Path) -> None:
    source = _model(tmp_path / "one.onnx", [1, -1, 4])

    with pytest.raises(SystemExit, match="the graph holds a batch of 1"):
        _changed(tmp_path, source, 2)


def test_a_graph_that_cannot_run_a_batch_is_refused(tmp_path: Path) -> None:
    source = _model(tmp_path / "one.onnx", [1, 6, 4])

    with pytest.raises(SystemExit, match="does not run with a batch of 2"):
        _changed(tmp_path, source, 2)


def test_a_model_of_another_batch_is_refused(tmp_path: Path) -> None:
    source = _model(tmp_path / "two.onnx", [0, -1, 4], batch=2)

    with pytest.raises(SystemExit, match="for one image"):
        _changed(tmp_path, source, 4)


def test_a_batch_of_no_images_is_refused(tmp_path: Path) -> None:
    source = _model(tmp_path / "one.onnx", [0, -1, 4])

    with pytest.raises(SystemExit, match="at least 1 image"):
        _changed(tmp_path, source, 0)


def test_a_model_without_the_tensors_of_a_detector_is_refused(tmp_path: Path) -> None:
    model = onnx.load(_model(tmp_path / "one.onnx", [0, -1, 4]))
    del model.graph.output[1]
    onnx.save(model, tmp_path / "no_scores.onnx")

    with pytest.raises(SystemExit, match="must take images and give"):
        _changed(tmp_path, str(tmp_path / "no_scores.onnx"), 2)
