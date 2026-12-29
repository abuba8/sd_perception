"""Build what the game needs to drive itself in a browser, without Python.

    pip install onnx onnxscript
    python -m sim.tools.build_web_pilot        # writes sim/web/autopilot/

Exports the four networks to ONNX and packs the Python code that Pyodide runs.
The page finds them when it is opened with ``?offline``, for example on a static
web host. Weights are stored as float16 (half the download) and calculated with
as float32.
"""

from __future__ import annotations

import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper

from perception.models.segnet import load_segnet
from perception.models.signnet import SignNet
from perception.segmentation import fuse_batch_norms

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "weights"
OUT = ROOT / "sim" / "web" / "autopilot"
SOURCES = ("perception/*.py", "control/*.py", "configs/cameras/sim.yaml",
           "sim/__init__.py", "sim/web_pilot/*.py")
OPSET = 17


def halve_weights(model: onnx.ModelProto) -> None:
    """Store large float32 weights as float16, followed by a cast back."""
    graph, casts = model.graph, []
    for weight in graph.initializer:
        if weight.data_type != TensorProto.FLOAT or np.prod(weight.dims) < 256:
            continue
        name = weight.name
        small = numpy_helper.to_array(weight).astype(np.float16)
        weight.CopyFrom(numpy_helper.from_array(small, name + "_f16"))
        casts.append(helper.make_node("Cast", [name + "_f16"], [name], to=TensorProto.FLOAT))
    nodes = casts + list(graph.node)
    del graph.node[:]
    graph.node.extend(nodes)


def save(path: Path, name: str) -> None:
    model = onnx.load(path)
    halve_weights(model)
    onnx.checker.check_model(model)
    onnx.save(model, OUT / f"{name}.onnx")
    print(f"{name}.onnx  {(OUT / f'{name}.onnx').stat().st_size / 1e6:.1f} MB")


def export(network: torch.nn.Module, example: torch.Tensor, name: str, folder: Path) -> None:
    path = folder / f"{name}.onnx"
    torch.onnx.export(network.eval(), (example,), str(path), opset_version=OPSET,
                      input_names=["image"], dynamo=False)
    save(path, name)


def export_yolo(name: str, folder: Path) -> None:
    from ultralytics import YOLO

    copy = shutil.copy(WEIGHTS / f"{name}.pt", folder)     # ultralytics writes next to it
    save(Path(YOLO(copy).export(format="onnx", dynamic=True, opset=OPSET, simplify=False,
                                device="cpu", verbose=False)), name)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        export_yolo("detector", folder)
        export_yolo("sign_detector", folder)
        segnet, _ = load_segnet(WEIGHTS / "segmentation.pt")
        segnet.eval()
        fuse_batch_norms(segnet)
        export(segnet, torch.zeros(1, 3, 384, 512), "segmentation", folder)
        signnet = SignNet()
        signnet.load_state_dict(torch.load(WEIGHTS / "sign_classifier.pt", map_location="cpu",
                                           weights_only=True)["state_dict"])
        export(signnet, torch.zeros(1, 3, 40, 40), "sign_classifier", folder)

    with zipfile.ZipFile(OUT / "pilot.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for pattern in SOURCES:
            for path in sorted(ROOT.glob(pattern)):
                archive.write(path, path.relative_to(ROOT))
        stub = ROOT / "sim" / "web_pilot" / "scipy_stub"
        for path in sorted(stub.rglob("*.py")):
            archive.write(path, path.relative_to(stub))
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
