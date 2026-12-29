"""The browser's autopilot must see and decide what the PyTorch one does."""

from __future__ import annotations

import asyncio
import importlib.util
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

from perception import yolo_onnx

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "sim" / "web" / "autopilot"
PICTURES = ("sim_sample", "detector_kitti", "detector_comma10k", "signs_stop_composites")


def test_small_assignment_solver_is_as_good_as_scipy():
    path = ROOT / "sim" / "web_pilot" / "scipy_stub" / "scipy" / "optimize.py"
    spec = importlib.util.spec_from_file_location("scipy_stub_optimize", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rng = np.random.default_rng(0)
    for _ in range(400):
        cost = rng.uniform(-1, 1, rng.integers(0, 8, 2))
        rows, columns = module.linear_sum_assignment(cost)
        expected = linear_sum_assignment(cost)
        assert len(rows) == min(cost.shape) == len(set(columns))
        assert list(rows) == sorted(rows)
        assert cost[rows, columns].sum() == pytest.approx(cost[expected].sum())


def test_letterbox_round_trip():
    picture = np.zeros((216, 320, 3), np.uint8)
    assert yolo_onnx.to_network(picture, 640).shape == (1, 3, 448, 640)
    # A box in the middle of the padded picture is in the middle of the original.
    output = np.array([[[320.0], [224.0], [100.0], [50.0], [0.9]]], np.float32)
    boxes, scores, ids = yolo_onnx.from_network(output, (216, 320), 640, 0.3, 0.5)
    assert boxes[0] == pytest.approx([135, 95.5, 185, 120.5])
    assert scores[0] == pytest.approx(0.9) and ids[0] == 0


def test_browser_code_does_not_need_pytorch():
    code = ("import sys\nfor name in ('torch', 'ultralytics', 'timm'): sys.modules[name] = None\n"
            "import sim.web_pilot.pilot as p\np.WebPilot(None)")
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)


@pytest.fixture(scope="module")
def pilots():
    if not (MODELS / "detector.onnx").exists():
        pytest.skip("run python -m sim.tools.build_web_pilot first")
    onnxruntime = pytest.importorskip("onnxruntime")
    from control.closed_loop import VisionPerception
    from sim.web_pilot.pilot import WebPilot

    sessions = {p.stem: onnxruntime.InferenceSession(str(p), providers=["CPUExecutionProvider"])
                for p in MODELS.glob("*.onnx")}

    async def run(name, array):
        session = sessions[name]
        return session.run(None, {session.get_inputs()[0].name: array})

    return WebPilot(run), VisionPerception("cpu")._pipeline


@pytest.mark.parametrize("name", PICTURES)
def test_onnx_pipeline_sees_what_the_pytorch_pipeline_sees(pilots, name):
    web, original = pilots
    sheet = cv2.imread(str(ROOT / "reports" / f"{name}.jpg"))
    frame = cv2.resize(sheet[: sheet.shape[0] // 2, : sheet.shape[1] // 2], (640, 480))
    web.reset()
    original.reset()
    for i in range(3):                      # tracks and votes need a few frames
        ours = asyncio.run(web.perceive(frame, i / 10))
        theirs = original.process(frame, i / 10)
    assert [d.class_name for d in ours.detections] == [d.class_name for d in theirs.detections]
    for a, b in zip(ours.detections, theirs.detections):
        assert np.abs(np.subtract(a.bbox, b.bbox)).max() <= 1
        assert a.confidence == pytest.approx(b.confidence, abs=0.02)
    assert [s.label for s in ours.signs] == [s.label for s in theirs.signs]
    assert (ours.segmentation.class_map == theirs.segmentation.class_map).mean() > 0.998
    assert np.abs(ours.segmentation.lane_prob - theirs.segmentation.lane_prob).max() < 0.05
    assert (ours.ego_lane is None) == (theirs.ego_lane is None)
