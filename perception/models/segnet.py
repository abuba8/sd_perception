"""The multi-task segmentation network: one encoder, two output heads.

::

    image ──► encoder (ResNet-18-D, ImageNet weights)
               │ 1/2     │ 1/4    │ 1/8    │ 1/16   │ 1/32
               │         │        │        │        ▼
               │         │        │        │      + global average ("what scene is this?")
               │         ▼        ▼        ▼        │
               │        add ◄─── add ◄─── add ◄─────┘   decoder: upsample and add
               │         │
               │         ├──► semantic head, 1/4 resolution, 5 classes
               ▼         ▼
              add ◄── upsample
               └────────────► lane head, 1/2 resolution, 1 channel

Sharing the encoder makes the second task almost free. The lane head gets its
own, finer stage because a lane line is often only 1-3 pixels wide: at 1/4
resolution it would be thinner than one cell.

The network takes uint8-range RGB and normalises it itself, so training and
inference cannot use different constants.
"""

from __future__ import annotations

from pathlib import Path

import timm
import torch
from torch import nn
from torch.nn import functional as F

from perception.seg_image import STRIDE  # noqa: F401 - part of this network's contract
from perception.types import SEG_CLASS_NAMES

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def conv_bn_relu(in_ch: int, out_ch: int, kernel: int = 3) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


def upsample_to(x: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    return F.interpolate(x, size=reference.shape[-2:], mode="bilinear", align_corners=False)


class SegNet(nn.Module):
    """Returns raw scores ``(semantic (N,5,H/4,W/4), lane (N,1,H/2,W/2))``."""

    def __init__(self, width: int = 64, lane_width: int = 32,
                 encoder_weights: Path | str | None = None) -> None:
        super().__init__()
        self.settings = {"width": width, "lane_width": lane_width}
        self.encoder = timm.create_model("resnet18d", pretrained=False, features_only=True)
        # The very last residual block alone holds 40% of the encoder's weights
        # (4.7M of 11.2M). Context comes from the global average instead, and
        # the file shrinks from 24 MB to 14 MB.
        self.encoder.layer4 = self.encoder.layer4[:1]
        if encoder_weights is not None:
            state = torch.load(encoder_weights, map_location="cpu", weights_only=True)
            missing = self.encoder.load_state_dict(state, strict=False).missing_keys
            if missing:
                raise ValueError(f"{encoder_weights} lacks {len(missing)} encoder tensors")

        half, *skips, deepest = self.encoder.feature_info.channels()
        self.top = conv_bn_relu(deepest, width, kernel=1)
        self.global_context = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(deepest, width, 1))
        # Lists run from coarse (1/16) to fine (1/4).
        self.laterals = nn.ModuleList(nn.Conv2d(ch, width, 1) for ch in reversed(skips))
        self.smooth = nn.ModuleList(conv_bn_relu(width, width) for _ in skips)

        self.semantic_head = nn.Sequential(
            conv_bn_relu(width, width), nn.Dropout2d(0.1),
            nn.Conv2d(width, len(SEG_CLASS_NAMES), 1))

        self.lane_from_decoder = nn.Conv2d(width, lane_width, 1)
        self.lane_from_encoder = nn.Conv2d(half, lane_width, 1)
        self.lane_head = nn.Sequential(
            conv_bn_relu(lane_width, lane_width), conv_bn_relu(lane_width, lane_width),
            nn.Conv2d(lane_width, 1, 1))

        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1) * 255,
                             persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1) * 255,
                             persistent=False)

    def forward(self, rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        half, *skips, deepest = self.encoder((rgb.float() - self.mean) / self.std)
        x = self.top(deepest) + self.global_context(deepest)
        for skip, lateral, smooth in zip(reversed(skips), self.laterals, self.smooth):
            x = smooth(upsample_to(x, skip) + lateral(skip))
        semantic = self.semantic_head(x)
        lane = upsample_to(self.lane_from_decoder(x), half) + self.lane_from_encoder(half)
        return semantic, self.lane_head(lane)


def save_segnet(model: SegNet, path: Path | str, **metadata: object) -> None:
    """Save weights as float16: half the file, no measurable change in output."""
    state = {k: v.half() if v.is_floating_point() else v
             for k, v in model.state_dict().items()}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"settings": model.settings, "state": state, "metadata": metadata}, path)


def load_segnet(path: Path | str) -> tuple[SegNet, dict]:
    """Rebuild a network saved by :func:`save_segnet`; returns ``(model, metadata)``."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = SegNet(**checkpoint["settings"])
    model.load_state_dict(checkpoint["state"])
    return model, checkpoint["metadata"]
