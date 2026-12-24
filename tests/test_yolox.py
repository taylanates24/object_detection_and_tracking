"""The YOLOX network of the export; needs PyTorch."""

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from export.yolox import Yolox, decode_boxes, load_checkpoint  # noqa: E402


def _small(classes: int = 3) -> Yolox:
    torch.manual_seed(0)
    return Yolox(classes, width=8, depth=1).eval()


def test_one_box_and_its_scores_for_every_cell_of_the_three_strides() -> None:
    with torch.inference_mode():
        boxes, scores = _small()(torch.zeros(1, 3, 64, 96))

    cells = 8 * 12 + 4 * 6 + 2 * 3
    assert boxes.shape == (1, cells, 4)
    assert scores.shape == (1, cells, 3)


def test_boxes_are_decoded_from_the_cell_and_the_stride() -> None:
    raw = torch.zeros(1, 4, 2, 3)  # 2 rows, 3 columns
    raw[0, :, 1, 2] = torch.tensor([0.5, 0.25, torch.tensor(2.0).log(), 0.0])

    boxes = decode_boxes(raw, stride=16)

    # no offset and a size of one cell, centred on the corner of the cell
    assert boxes[0, :, 0, 0].tolist() == [-8, -8, 8, 8]
    # column 2 is x, row 1 is y: centre (40, 20), width 32, height 16
    assert boxes[0, :, 1, 2].tolist() == pytest.approx([24, 12, 56, 28])


def test_the_cells_of_a_wide_image_are_listed_row_by_row() -> None:
    network = _small()
    for conv in network.bbox_head.multi_level_conv_reg:
        torch.nn.init.zeros_(conv.weight)
        torch.nn.init.zeros_(conv.bias)

    with torch.inference_mode():
        boxes = network(torch.zeros(1, 3, 32, 64))[0][0]

    centres = (boxes[:, :2] + boxes[:, 2:]) / 2
    # stride 8: 4 rows of 8 cells; a swap of height and width would move these
    assert centres[7].tolist() == [56, 0]
    assert centres[8].tolist() == [0, 8]
    assert centres[:, 0].max() == 56
    assert centres[:, 1].max() == 24


def test_a_checkpoint_is_loaded_without_its_averaged_copy(tmp_path: Path) -> None:
    saved = _small(classes=5)
    weights = dict(saved.state_dict())
    weights["ema_backbone_stem_conv_conv_weight"] = torch.zeros(1)
    path = str(tmp_path / "model.pth")
    torch.save({"state_dict": weights, "meta": {}}, path)

    loaded = load_checkpoint(path, width=8, depth=1)

    images = torch.rand(1, 3, 32, 32)
    with torch.inference_mode():
        expected = saved(images)
        found = loaded(images)
    assert torch.equal(found[0], expected[0])
    assert torch.equal(found[1], expected[1])


def test_a_checkpoint_of_another_size_is_refused(tmp_path: Path) -> None:
    path = str(tmp_path / "model.pth")
    torch.save({"state_dict": _small().state_dict()}, path)

    with pytest.raises(RuntimeError, match="Missing key"):
        load_checkpoint(path, width=8, depth=2)
