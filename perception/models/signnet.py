"""SignNet: a small CNN that names a cropped traffic sign.

Input  (N, 3, 40, 40) RGB crop, scaled to 0..1.
Output (N, 44) logits: the 43 official GTSRB classes, then BACKGROUND_ID.

Why a 44th "background" class? A softmax over real signs must always pick a
sign; shown a tail light it still answers *something*. Training on real
non-sign crops gives the network a way to say "this is not a sign at all".

Why so small? The input is 40x40 px. Six convolutions already see the whole
sign (see the receptive-field table in docs/notes/signs.md), and the network
runs once per detected sign on a CPU that is busy with three other networks.
"""

from __future__ import annotations

import torch
from torch import nn

INPUT_SIZE = 40
NUM_SIGN_CLASSES = 43
BACKGROUND_ID = 43

# Index = official GTSRB class id.
SIGN_NAMES: tuple[str, ...] = (
    "Speed limit 20", "Speed limit 30", "Speed limit 50", "Speed limit 60",
    "Speed limit 70", "Speed limit 80", "End of speed limit 80", "Speed limit 100",
    "Speed limit 120", "No overtaking", "No overtaking for trucks",
    "Right of way at next intersection", "Priority road", "Yield", "Stop",
    "No vehicles", "No trucks", "No entry", "General caution",
    "Dangerous curve left", "Dangerous curve right", "Double curve", "Bumpy road",
    "Slippery road", "Road narrows on the right", "Road work", "Traffic signals",
    "Pedestrians", "Children crossing", "Bicycles crossing", "Ice or snow",
    "Wild animals crossing", "End of all limits", "Turn right ahead",
    "Turn left ahead", "Ahead only", "Straight or right", "Straight or left",
    "Keep right", "Keep left", "Roundabout", "End of no overtaking",
    "End of no overtaking for trucks",
)

STOP_ID = 14
YIELD_ID = 13
SPEED_LIMITS_KMH: dict[int, int] = {0: 20, 1: 30, 2: 50, 3: 60, 4: 70, 5: 80, 7: 100, 8: 120}


def _conv(in_channels: int, out_channels: int, stride: int = 1) -> nn.Sequential:
    """3x3 convolution + batch norm + ReLU (bias is redundant before batch norm)."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, stride, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class SignNet(nn.Module):
    """Six conv layers, global average pooling, one linear layer (0.26 M weights)."""

    def __init__(self, num_outputs: int = NUM_SIGN_CLASSES + 1) -> None:
        super().__init__()
        self.features = nn.Sequential(
            _conv(3, 24),
            _conv(24, 32, stride=2),                    # 40 -> 20
            _conv(32, 48),
            nn.MaxPool2d(2),                            # 20 -> 10
            _conv(48, 96),
            _conv(96, 96),
            nn.MaxPool2d(2),                            # 10 -> 5
            _conv(96, 128),
        )
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, num_outputs))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Centre the input so that the first batch norm starts well-conditioned.
        features = self.features((x - 0.45) / 0.25)
        return self.head(features.mean(dim=(2, 3)))
