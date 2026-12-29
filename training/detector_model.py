"""Turn stock YOLO11 (80 COCO classes) into our 5-class model, gently.

Ultralytics' normal route rebuilds the network for the new class count. That
throws away the whole classification branch, because its width depends on the
number of classes, and the network has to relearn what a car is. We keep every
pretrained layer and only cut the last one down, *copying* COCO's rows for the
classes we want. Before the first training step the model therefore already
detects cars, people and traffic lights as well as the stock network does.
"""

from __future__ import annotations

import torch
from torch import nn
from ultralytics.nn.tasks import DetectionModel

from perception.detector import DETECTOR_CLASSES
from perception.types import (
    CLASS_CAR,
    CLASS_CYCLIST,
    CLASS_PEDESTRIAN,
    CLASS_TRAFFIC_LIGHT,
    CLASS_TRUCK,
)

# The COCO class each of our classes starts from.
COCO_PARENT = {
    CLASS_CAR: "car",
    CLASS_TRUCK: "truck",
    CLASS_PEDESTRIAN: "person",
    CLASS_CYCLIST: "bicycle",
    CLASS_TRAFFIC_LIGHT: "traffic light",
}


class Bf16DetectionModel(DetectionModel):
    """DetectionModel whose forward pass in ``loss`` runs in bfloat16 on CPU.

    Ultralytics supports mixed precision only on GPUs. Recent Xeons and AMD
    chips multiply bfloat16 matrices 2-3x faster than float32. Only the
    convolutions use it; the loss is computed in float32, because box
    coordinates need more than bfloat16's 8 significant bits.
    """

    def loss(self, batch: dict, preds=None):
        if preds is None:
            with torch.autocast("cpu", dtype=torch.bfloat16):
                preds = self.forward(batch["img"])
        return super().loss(batch, _to_float32(preds))


def _to_float32(value):
    """Cast every tensor in a nested prediction structure to float32."""
    if isinstance(value, torch.Tensor):
        return value.float()
    if isinstance(value, dict):
        return {k: _to_float32(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_to_float32(v) for v in value)
    return value


def adapt_to_road_users(model: DetectionModel) -> DetectionModel:
    """Shrink a COCO model's class layer to ``DETECTOR_CLASSES``, in place.

    A model that already has our classes (continuing a run) is left alone.
    """
    if tuple(model.names.values()) == DETECTOR_CLASSES:
        return model
    coco_id = {name: index for index, name in model.names.items()}
    rows = [coco_id[COCO_PARENT[name]] for name in DETECTOR_CLASSES]

    head = model.model[-1]
    for branch in head.cv3:                       # one branch per stride: 8, 16, 32
        old = branch[-1]                          # 1x1 conv, one filter per class
        new = nn.Conv2d(old.in_channels, len(rows), kernel_size=1)
        new.weight.data.copy_(old.weight.data[rows])
        new.bias.data.copy_(old.bias.data[rows])
        branch[-1] = new
    head.nc = len(rows)
    head.no = head.nc + 4 * head.reg_max          # outputs per grid cell
    model.names = dict(enumerate(DETECTOR_CLASSES))
    model.yaml["nc"] = head.nc
    return model


def export_checkpoint(source: str, target: str) -> None:
    """Save the smoothed (EMA) weights alone, loadable without this module."""
    # weights_only=False: this is a checkpoint our own training run just wrote.
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    model = checkpoint["ema"] or checkpoint["model"]
    model.__class__ = DetectionModel
    model.criterion = None
    torch.save({"model": model.half(), "train_args": checkpoint["train_args"],
                "epoch": checkpoint["epoch"], "date": checkpoint["date"],
                "version": checkpoint["version"], "license": checkpoint["license"]},
               target)
