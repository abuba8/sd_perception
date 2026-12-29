"""Tests of the game bridge: the server alone, a fake game, then the real one.

Only the last part needs Chrome; it is skipped where there is none.
"""

from __future__ import annotations

import http.client
import json
import os
import shutil
import struct
import subprocess
import threading
import time

import cv2
import numpy as np
import pytest
from websockets.exceptions import InvalidStatus
from websockets.sync.client import connect

from perception.types import SEG_LANE, SEG_MOVABLE, SEG_ROAD, SEG_UNDRIVABLE, ControlCommand
from sim import bridge as bridge_module
from sim.bridge import WEB_ROOT, SimBridge, SimError, _decode_truth, _parse, _Server
from sim.browser import find_chrome

GT_KEYS = {"lateral_offset_m", "heading_error_rad", "curvature", "lane_width_m", "collision",
           "lead_distance_m", "next_stop_line_m", "next_stop_kind", "light_state",
           "speed_limit_kmh", "route_progress_m", "route_length_m"}


# -- the server alone ---------------------------------------------------------

@pytest.fixture
def server():
    s = _Server("127.0.0.1", 0, on_message=lambda header, picture: None)
    yield s
    s.close()


def _get(server: _Server, path: str, host: str | None = None) -> tuple[int, bytes]:
    connection = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5)
    connection.request("GET", path, headers={"Host": host} if host else {})
    response = connection.getresponse()
    return response.status, response.read()


def test_serves_the_game_page(server):
    status, body = _get(server, "/?scenario=town")
    assert status == 200 and b"<canvas" in body


@pytest.mark.parametrize("path", ["/../bridge.py", "/%2e%2e/bridge.py", "/js/../../bridge.py", "/nothing.js"])
def test_serves_nothing_outside_the_web_folder(server, path):
    assert _get(server, path)[0] == 404


def test_refuses_a_foreign_host_name(server):
    # DNS rebinding: an attacker's domain that resolves to 127.0.0.1.
    assert _get(server, "/", host="evil.example")[0] == 403


@pytest.mark.parametrize("origin", ["https://evil.example", None])
def test_websocket_refuses_other_websites(server, origin):
    with pytest.raises(InvalidStatus):
        connect(f"ws://127.0.0.1:{server.port}/ws", origin=origin)


def test_window_prefers_chrome_and_falls_back(monkeypatch):
    started, opened = [], []
    monkeypatch.setattr(bridge_module.subprocess, "Popen", lambda args, **kwargs: started.append(args))
    monkeypatch.setattr(bridge_module.webbrowser, "open", lambda url, new=0: opened.append(url) or True)
    monkeypatch.setattr(bridge_module, "find_chrome", lambda: "/some/chrome")
    bridge_module.open_window("http://x/")
    assert started == [["/some/chrome", "--new-window", "http://x/"]] and not opened
    monkeypatch.setattr(bridge_module, "find_chrome", lambda: None)
    bridge_module.open_window("http://x/")
    assert len(started) == 1 and opened == ["http://x/"]


# -- message format -----------------------------------------------------------

def _message(header: dict, picture: bytes) -> bytes:
    text = json.dumps(header).encode()
    return struct.pack("<I", len(text)) + text + picture


def test_parse_splits_json_and_picture():
    assert _parse(_message({"id": 3, "name": "ä"}, b"\x00\xffjpeg")) == ({"id": 3, "name": "ä"}, b"\x00\xffjpeg")


def test_truth_picture_yields_classes_and_visible_boxes():
    picture = np.zeros((480, 640, 3), np.uint8)
    picture[:240, :, 2] = SEG_UNDRIVABLE
    picture[100:140, 200:260, 2] = SEG_MOVABLE
    picture[100:140, 200:260, 1] = 1                    # object number 1
    png = cv2.imencode(".png", picture)[1].tobytes()
    truth = _decode_truth(png, [{"id": 1, "class": "car"}, {"id": 2, "class": "car"}])
    assert truth.mask[0, 0] == SEG_UNDRIVABLE and truth.mask[400, 0] == SEG_ROAD
    assert truth.objects[0]["bbox"] == [200, 100, 260, 140]
    assert "bbox" not in truth.objects[1]               # completely hidden


# -- a fake game --------------------------------------------------------------

class FakeGame:
    """Speaks the browser's side of the protocol from a thread."""

    def __init__(self, port: int) -> None:
        self.socket = connect(f"ws://127.0.0.1:{port}/ws", origin=f"http://127.0.0.1:{port}")
        self.time = 0.0
        self.received: list[dict] = []
        threading.Thread(target=self._run, daemon=True).start()

    def observation(self, request_id: int | None) -> bytes:
        frame = cv2.imencode(".jpg", np.zeros((480, 640, 3), np.uint8))[1].tobytes()
        ego = {"speed_mps": 1.0, "timestamp_s": self.time}
        return _message({"type": "obs", "id": request_id, "ego": ego, "gt": {}, "done": False,
                         "manual": False, "episode": 1}, frame)

    def _run(self) -> None:
        for text in self.socket:
            if isinstance(text, bytes):
                continue
            message = json.loads(text)
            self.received.append(message)
            if message["type"] == "reset" and message["seed"] == 13:
                self.socket.send(_message({"type": "error", "id": message["id"], "error": "unlucky"}, b""))
            elif "id" in message:
                self.time += message.get("dt", 0.0)
                self.socket.send(self.observation(message["id"]))


@pytest.fixture
def fake_link():
    """A bridge connected to a FakeGame: (make(lockstep) -> (bridge, game))."""
    opened: list[SimBridge] = []

    def make(lockstep: bool) -> tuple[SimBridge, FakeGame]:
        # The bridge blocks until a page connects, so the game must come from
        # another thread, and must be told the port beforehand.
        probe = _Server("127.0.0.1", 0, on_message=lambda h, p: None)
        port = probe.port
        probe.close()
        games: list[FakeGame] = []

        def join() -> None:
            for _ in range(100):
                try:
                    games.append(FakeGame(port))
                    return
                except OSError:
                    time.sleep(0.05)

        thread = threading.Thread(target=join)
        thread.start()
        bridge = SimBridge(port=port, lockstep=lockstep, launch_browser=False, timeout_s=5)
        thread.join()
        opened.append(bridge)
        return bridge, games[0]

    yield make
    for bridge in opened:
        bridge.close()


def test_lockstep_waits_for_the_answer_to_each_command(fake_link):
    bridge, game = fake_link(lockstep=True)
    assert bridge.reset("empty", seed=4).frame_bgr.shape == (480, 640, 3)
    times = [bridge.step(ControlCommand(steer=0.1)).ego.timestamp_s for _ in range(3)]
    assert times == pytest.approx([0.1, 0.2, 0.3])
    assert game.received[0]["scenario"] == "empty" and game.received[0]["seed"] == 4
    assert game.received[-1]["command"]["steer"] == 0.1


def test_realtime_returns_the_newest_frame_once(fake_link):
    bridge, game = fake_link(lockstep=False)
    bridge.reset("empty")
    for game.time in (1.0, 2.0, 3.0):
        game.socket.send(game.observation(None))
    time.sleep(0.3)
    assert bridge.step(ControlCommand()).ego.timestamp_s == 3.0
    threading.Timer(0.2, lambda: (setattr(game, "time", 4.0), game.socket.send(game.observation(None)))).start()
    assert bridge.step(ControlCommand()).ego.timestamp_s == 4.0


def test_slow_realtime_client_is_told_to_use_lockstep(fake_link, caplog, monkeypatch):
    bridge, game = fake_link(lockstep=False)
    bridge.reset("empty")
    clock = iter(np.arange(0, 100, 0.8))
    monkeypatch.setattr(bridge, "_wait", lambda take: ({"ego": {"speed_mps": 0.0}, "gt": {}, "done": False,
                        "manual": False, "episode": 1}, cv2.imencode(".jpg", np.zeros((8, 8, 3), np.uint8))[1].tobytes()))
    monkeypatch.setattr("sim.bridge.time.monotonic", lambda: next(clock))
    for _ in range(9):
        bridge.step(ControlCommand())
    hints = [r for r in caplog.records if "lockstep" in r.message]
    assert len(hints) == 1


def test_errors_in_the_game_reach_the_caller(fake_link):
    bridge, game = fake_link(lockstep=True)
    with pytest.raises(SimError, match="unlucky"):
        bridge.reset(seed=13)
    game.socket.close()
    with pytest.raises(SimError):
        bridge.step(ControlCommand())


def test_missing_browser_times_out_and_frees_the_port():
    with pytest.raises(SimError, match="no browser"):
        SimBridge(port=0, launch_browser=False, timeout_s=0.3)
    assert not [t for t in threading.enumerate() if t.name == "sim-server" and t.is_alive()]


def test_bridge_can_start_before_any_page_and_wait_for_one():
    with SimBridge(port=0, launch_browser=False, wait=False, timeout_s=5) as bridge:
        assert not bridge.wait_for_page(timeout_s=0.1)
        game = FakeGame(int(bridge.url.rsplit(":", 1)[1].strip("/")))
        assert bridge.wait_for_page(timeout_s=5)
        assert bridge.reset("empty").frame_bgr.shape == (480, 640, 3)
        game.socket.close()


@pytest.mark.parametrize("lockstep", [True, False])
def test_reloading_the_page_needs_a_new_reset(fake_link, lockstep):
    bridge, old = fake_link(lockstep=lockstep)
    bridge.reset("empty")
    new = FakeGame(int(bridge.url.rsplit(":", 1)[1].strip("/")))   # a second tab, or a reload
    with pytest.raises(SimError, match="reloaded"):
        bridge.step(ControlCommand())
    bridge.reset("empty")
    new.socket.send(new.observation(None))
    bridge.step(ControlCommand())
    assert [m["type"] for m in old.received] == ["reset"]


# -- seeds ----------------------------------------------------------------------

_LAYOUTS = """
const { SCENARIOS } = await import(process.argv[1] + "/scenarios.js");
const { vary } = await import(process.argv[1] + "/variation.js");
console.log(JSON.stringify({ written: SCENARIOS, seeds: [...Array(200).keys()].map((seed) =>
  Object.fromEntries(Object.entries(SCENARIOS).map(([name, s]) => [name, vary(s, seed)]))) }));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node to run the scenario code")
def test_every_seed_gives_a_different_but_sane_layout():
    out = subprocess.run(["node", "--input-type=module", "-e", _LAYOUTS, (WEB_ROOT / "js").as_uri()],
                         capture_output=True, text=True, check=True)
    data = json.loads(out.stdout)
    assert data["seeds"][0] == data["written"]              # seed 0 = as written
    leads = {round(layout["highway"]["traffic"][0]["s"], 3) for layout in data["seeds"]}
    assert len(leads) == 200
    for layout in data["seeds"]:
        for scenario in layout.values():
            cars = [a for a in scenario["traffic"] if a["kind"] in ("car", "truck")]
            for i, a in enumerate(cars):
                for b in cars[i + 1:]:
                    if abs(a["d"] - b["d"]) < 2:
                        long = 9 if "truck" in (a["kind"], b["kind"]) else 5
                        assert abs(a["s"] - b["s"]) > long
            for a in (a for a in cars if a["speed"] == 0):
                assert any(bay["s0"] + 2.5 < a["s"] < bay["s1"] - 2.5 for bay in scenario["parking"])
        lead = layout["highway"]["traffic"][0]
        # Our car tops out near 15 m/s: a faster lead would never be followed.
        assert 60 < lead["s"] < 90 and 8 < lead["speed"] < 13
        crossing = next(a for a in layout["town"]["traffic"] if a.get("crossing"))
        # From 30 km/h, reacting for 1 s and braking at 4 m/s^2 takes 17 m, plus
        # 2 m from camera to bumper.
        assert crossing["trigger"] > 25


# -- the real game ------------------------------------------------------------

needs_chrome = pytest.mark.skipif(find_chrome() is None, reason="no Chrome installed")


@pytest.fixture(scope="module")
def sim():
    with SimBridge(port=0, scenario="empty", timeout_s=240) as bridge:
        yield bridge


def _drive(sim: SimBridge, command: ControlCommand, steps: int):
    for _ in range(steps):
        obs = sim.step(command)
    return obs


@needs_chrome
def test_reset_gives_a_frame_and_complete_ground_truth(sim):
    obs = sim.reset("empty", seed=0)
    assert obs.frame_bgr.shape == (480, 640, 3)
    assert obs.frame_bgr.std() > 20                      # a picture, not a blank
    assert set(obs.gt) == GT_KEYS
    assert not obs.done


@needs_chrome
def test_same_seed_and_commands_repeat_exactly(sim):
    runs = []
    for _ in range(2):
        sim.reset("curves", seed=3)
        runs.append(_drive(sim, ControlCommand(steer=0.02, throttle=0.5), 4))
    assert runs[0].gt == runs[1].gt and runs[0].ego == runs[1].ego
    assert np.array_equal(runs[0].frame_bgr, runs[1].frame_bgr)


@needs_chrome
def test_another_seed_changes_the_traffic(sim):
    lead = [sim.reset("highway", seed=seed).gt["lead_distance_m"] for seed in (0, 1, 1)]
    assert lead[0] != lead[1] and lead[1] == lead[2]


@needs_chrome
def test_positive_steer_goes_left_and_brakes_stop(sim):
    sim.reset("empty")
    obs = _drive(sim, ControlCommand(steer=0.1, throttle=0.2), 8)
    assert obs.gt["lateral_offset_m"] > 0.05 and obs.gt["heading_error_rad"] > 0
    obs = _drive(sim, ControlCommand(brake=1.0), 15)
    assert obs.ego.speed_mps == 0.0


@needs_chrome
def test_camera_matches_the_contract(sim):
    """The painted edge lines must appear where a 65 degree, 1.22 m high pinhole
    camera with zero pitch puts them."""
    sim.reset("empty")
    mask = sim.truth().mask
    focal = 320 / np.tan(np.radians(32.5))
    for distance in (6.0, 10.0, 20.0):
        row = int(240 + focal * 1.22 / distance)
        for lateral in (-1.8, 5.4) if distance > 9 else (-1.8,):
            column = int(320 - focal * lateral / distance)
            assert SEG_LANE in mask[row, column - 2 : column + 3]
        assert mask[row, 320] == SEG_ROAD
    assert (mask[:200] == SEG_UNDRIVABLE).all()          # nothing but sky and trees


@needs_chrome
def test_closing_the_bridge_ends_chrome():
    def chromes() -> int:
        count = 0
        for pid in filter(str.isdigit, os.listdir("/proc")):
            try:
                with open(f"/proc/{pid}/cmdline", "rb") as f:
                    count += b"--headless" in f.read() and _descends_from_us(int(pid))
            except OSError:
                pass
        return count

    if not os.path.isdir("/proc"):
        pytest.skip("needs /proc")
    before = chromes()
    bridge = SimBridge(port=0, scenario="empty", timeout_s=240)
    assert chromes() > before
    bridge.close()
    time.sleep(1)
    assert chromes() == before


def _descends_from_us(pid: int) -> bool:
    while pid > 1:
        if pid == os.getpid():
            return True
        with open(f"/proc/{pid}/stat") as f:
            pid = int(f.read().rsplit(")", 1)[1].split()[1])
    return False
