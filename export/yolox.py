"""The YOLOX network with its box decoding, to load a checkpoint and export it.

YOLOX is from Ge et al., "YOLOX: Exceeding YOLO Series in 2021", arXiv:2107.08430.
The layer names and the sizes of the tensors are those of the mmdetection checkpoint.
"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

STRIDES = (8, 16, 32)  # input pixels per cell of the three outputs


class ConvBlock(nn.Module):
    """Convolution, batch norm and SiLU."""

    def __init__(self, inputs: int, outputs: int, size: int = 1, stride: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(inputs, outputs, size, stride, size // 2, bias=False)
        self.bn = nn.BatchNorm2d(outputs, eps=1e-3)

    def forward(self, x: Tensor) -> Tensor:
        y: Tensor = F.silu(self.bn(self.conv(x)))
        return y


class Bottleneck(nn.Module):
    """A 1x1 and a 3x3 convolution, with or without the input added."""

    def __init__(self, channels: int, shortcut: bool):
        super().__init__()
        self.conv1 = ConvBlock(channels, channels)
        self.conv2 = ConvBlock(channels, channels, 3)
        self.shortcut = shortcut

    def forward(self, x: Tensor) -> Tensor:
        y: Tensor = self.conv2(self.conv1(x))
        return x + y if self.shortcut else y


class CspLayer(nn.Module):
    """Two halves of the channels: one goes through bottlenecks, one past them."""

    def __init__(self, inputs: int, outputs: int, blocks: int, shortcut: bool):
        super().__init__()
        half = outputs // 2
        self.main_conv = ConvBlock(inputs, half)
        self.short_conv = ConvBlock(inputs, half)
        self.final_conv = ConvBlock(2 * half, outputs)
        self.blocks = nn.Sequential(
            *(Bottleneck(half, shortcut) for _ in range(blocks))
        )

    def forward(self, x: Tensor) -> Tensor:
        halves = (self.blocks(self.main_conv(x)), self.short_conv(x))
        y: Tensor = self.final_conv(torch.cat(halves, 1))
        return y


class Focus(nn.Module):
    """Halve the image by moving every other pixel into the channels."""

    def __init__(self, outputs: int):
        super().__init__()
        self.conv = ConvBlock(4 * 3, outputs, 3)

    def forward(self, x: Tensor) -> Tensor:
        # top left, bottom left, top right and bottom right pixel of every 2x2 cell
        parts = [x[..., row::2, column::2] for column in (0, 1) for row in (0, 1)]
        y: Tensor = self.conv(torch.cat(parts, 1))
        return y


class SppLayer(nn.Module):
    """Spatial pyramid pooling: the same place seen at four sizes."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = ConvBlock(channels, channels // 2)
        self.conv2 = ConvBlock(4 * (channels // 2), channels)

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv1(x)
        pooled = [F.max_pool2d(x, size, 1, size // 2) for size in (5, 9, 13)]
        y: Tensor = self.conv2(torch.cat([x, *pooled], 1))
        return y


class Backbone(nn.Module):
    """CSPDarknet: features at strides 8, 16 and 32."""

    def __init__(self, width: int, depth: int):
        super().__init__()
        self.stem = Focus(width)
        self.stage1 = self._stage(width, depth, shortcut=True)
        self.stage2 = self._stage(2 * width, 3 * depth, shortcut=True)
        self.stage3 = self._stage(4 * width, 3 * depth, shortcut=True)
        self.stage4 = nn.Sequential(
            ConvBlock(8 * width, 16 * width, 3, 2),
            SppLayer(16 * width),
            CspLayer(16 * width, 16 * width, depth, shortcut=False),
        )

    @staticmethod
    def _stage(inputs: int, blocks: int, shortcut: bool) -> nn.Sequential:
        return nn.Sequential(
            ConvBlock(inputs, 2 * inputs, 3, 2),
            CspLayer(2 * inputs, 2 * inputs, blocks, shortcut),
        )

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        stride8 = self.stage2(self.stage1(self.stem(x)))
        stride16 = self.stage3(stride8)
        return stride8, stride16, self.stage4(stride16)


def _upsample(x: Tensor) -> Tensor:
    return F.interpolate(x, scale_factor=2, mode="nearest")


class Neck(nn.Module):
    """PAFPN: mix the three features from the top down, then from the bottom up."""

    def __init__(self, width: int, depth: int):
        super().__init__()
        out = 4 * width
        self.reduce_layers = nn.ModuleList(
            [ConvBlock(16 * width, 8 * width), ConvBlock(8 * width, out)]
        )
        self.top_down_blocks = nn.ModuleList(
            [
                CspLayer(16 * width, 8 * width, depth, shortcut=False),
                CspLayer(8 * width, out, depth, shortcut=False),
            ]
        )
        self.downsamples = nn.ModuleList(
            [ConvBlock(out, out, 3, 2), ConvBlock(8 * width, 8 * width, 3, 2)]
        )
        self.bottom_up_blocks = nn.ModuleList(
            [
                CspLayer(8 * width, 8 * width, depth, shortcut=False),
                CspLayer(16 * width, 16 * width, depth, shortcut=False),
            ]
        )
        self.out_convs = nn.ModuleList(
            ConvBlock(channels, out) for channels in (out, 8 * width, 16 * width)
        )

    def forward(self, features: tuple[Tensor, Tensor, Tensor]) -> list[Tensor]:
        stride8, stride16, stride32 = features
        top32 = self.reduce_layers[0](stride32)
        mixed = torch.cat((_upsample(top32), stride16), 1)
        top16 = self.reduce_layers[1](self.top_down_blocks[0](mixed))
        out8 = self.top_down_blocks[1](torch.cat((_upsample(top16), stride8), 1))
        down = torch.cat((self.downsamples[0](out8), top16), 1)
        out16 = self.bottom_up_blocks[0](down)
        down = torch.cat((self.downsamples[1](out16), top32), 1)
        out32 = self.bottom_up_blocks[1](down)
        outputs = (out8, out16, out32)
        return [conv(x) for conv, x in zip(self.out_convs, outputs, strict=True)]


def decode_boxes(raw: Tensor, stride: int) -> Tensor:
    """Turn the box output of one stride into x1, y1, x2, y2 in input pixels.

    `raw` is (batch, 4, rows, columns): the centre as an offset from the cell, in
    cells, and the logarithm of the width and the height, in cells. The result has
    the same shape.
    """
    rows, columns = raw.shape[-2:]
    y, x = torch.meshgrid(
        torch.arange(rows, dtype=raw.dtype, device=raw.device),
        torch.arange(columns, dtype=raw.dtype, device=raw.device),
        indexing="ij",
    )
    centre = (raw[:, :2] + torch.stack((x, y))) * stride
    half = raw[:, 2:].exp() * stride / 2
    return torch.cat((centre - half, centre + half), 1)


class Head(nn.Module):
    """One pair of branches per stride: classes, and box with objectness."""

    def __init__(self, channels: int, classes: int):
        super().__init__()

        def branch() -> nn.Sequential:
            return nn.Sequential(
                ConvBlock(channels, channels, 3), ConvBlock(channels, channels, 3)
            )

        def outputs(count: int) -> nn.ModuleList:
            return nn.ModuleList(nn.Conv2d(channels, count, 1) for _ in STRIDES)

        self.multi_level_cls_convs = nn.ModuleList(branch() for _ in STRIDES)
        self.multi_level_reg_convs = nn.ModuleList(branch() for _ in STRIDES)
        self.multi_level_conv_cls = outputs(classes)
        self.multi_level_conv_reg = outputs(4)
        self.multi_level_conv_obj = outputs(1)

    def forward(self, features: list[Tensor]) -> tuple[Tensor, Tensor]:
        boxes, scores = [], []
        for level, (x, stride) in enumerate(zip(features, STRIDES, strict=True)):
            class_features = self.multi_level_cls_convs[level](x)
            box_features = self.multi_level_reg_convs[level](x)
            raw = self.multi_level_conv_reg[level](box_features)
            classes = self.multi_level_conv_cls[level](class_features).sigmoid()
            objects = self.multi_level_conv_obj[level](box_features).sigmoid()
            boxes.append(decode_boxes(raw, stride).flatten(2))
            scores.append((classes * objects).flatten(2))
        return (
            torch.cat(boxes, 2).transpose(1, 2),
            torch.cat(scores, 2).transpose(1, 2),
        )


class Yolox(nn.Module):
    """YOLOX. The defaults are the sizes of YOLOX-x.

    The input is (batch, 3, height, width), with a height and a width that are
    multiples of 32. It returns `boxes` (batch, n, 4), x1, y1, x2, y2 in input
    pixels, and `scores` (batch, n, classes), the class score times the objectness.
    """

    def __init__(self, classes: int, width: int = 80, depth: int = 4):
        super().__init__()
        self.backbone = Backbone(width, depth)
        self.neck = Neck(width, depth)
        self.bbox_head = Head(4 * width, classes)

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor]:
        found: tuple[Tensor, Tensor] = self.bbox_head(self.neck(self.backbone(images)))
        return found


def load_checkpoint(path: str, width: int = 80, depth: int = 4) -> Yolox:
    """Build the network and load the weights of a mmdetection checkpoint.

    A training run keeps a second, averaged copy of the weights under `ema_` names;
    it is left out, as the first version left it out. Every other tensor must fit.
    The number of classes is read from the checkpoint.
    """
    checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    weights = {
        name: value
        for name, value in checkpoint["state_dict"].items()
        if not name.startswith("ema_")
    }
    classes = weights["bbox_head.multi_level_conv_cls.0.weight"].shape[0]
    network = Yolox(classes, width, depth)
    network.load_state_dict(weights, strict=True)
    return network.eval()
