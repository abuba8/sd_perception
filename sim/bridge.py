"""Python side of the driving game.

``SimBridge`` serves the game's files and a WebSocket on one local port, opens
the page in Chrome and offers a small blocking API:

    with SimBridge(scenario="town") as sim:
        obs = sim.reset()
        while not obs.done:
            obs = sim.step(controller.step(pipeline.process(obs.frame_bgr, t), obs.ego))

Lockstep (default): the game waits for each command, then advances by ``dt``.
A run is then independent of how slow the networks are, and repeatable.
Realtime: the game follows the wall clock; ``step`` sends the command and
returns the newest frame that was not returned before. This needs a GPU: below
about 3 commands per second the car drives blind for metres at a time, and the
bridge logs a hint to use lockstep.

Threads: the server lives on an asyncio loop in a background thread, so that
the caller can stay ordinary synchronous code. The condition ``_news`` guards
the only data that both sides touch.
"""

from __future__ import annotations

import asyncio
import json
import logging
import mimetypes
import struct
import subprocess
import threading
import time
import webbrowser
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import asdict, dataclass, field
from http import HTTPStatus
from pathlib import Path
from urllib.parse import unquote, urlsplit

import cv2
import numpy as np
from websockets.asyncio.server import ServerConnection, serve
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Request, Response

from perception.types import ControlCommand, EgoState
from sim.browser import GL_FLAGS, find_chrome

log = logging.getLogger(__name__)

WEB_ROOT = Path(__file__).resolve().parent / "web"
MIN_REALTIME_HZ = 3.0
SCENARIOS = ("empty", "highway", "town", "curves")
_MIME = {".js": "text/javascript", ".glb": "model/gltf-binary", ".woff2": "font/woff2", ".webp": "image/webp"}


class SimError(RuntimeError):
    """The game failed, went away, or did not answer in time."""


@dataclass
class Observation:
    """One moment of the game. Perception may use ``frame_bgr`` and ``ego`` only."""

    frame_bgr: np.ndarray             # 640x480
    ego: EgoState
    gt: dict                          # SCORING ONLY
    done: bool                        # end of route, or collision
    manual: bool = False              # a human has taken over (key M)
    episode: int = 0                  # changes when the human presses R


@dataclass
class Truth:
    """Ground truth for measuring perception on the current frame."""

    mask: np.ndarray                  # (480, 640) uint8 of SEG_* ids
    object_ids: np.ndarray            # (480, 640) uint8, 0 = no object
    # One dict per object: id, class, distance_m, full_bbox (as if nothing hid
    # it) and, unless it is completely hidden, bbox of its visible pixels.
    objects: list[dict] = field(default_factory=list)


def _parse(message: bytes) -> tuple[dict, bytes]:
    """Split a game message: 4-byte JSON length, JSON, picture (see net.js)."""
    (length,) = struct.unpack_from("<I", message)
    return json.loads(message[4 : 4 + length]), message[4 + length :]


def _decode_truth(png: bytes, objects: list[dict]) -> Truth:
    """Unpack the picture drawn by captureTruth() in views.js."""
    bgr = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    mask, ids = bgr[..., 2].copy(), bgr[..., 1].copy()
    for obj in objects:
        rows, cols = np.nonzero(ids == obj["id"])
        if len(rows):
            obj["bbox"] = [int(cols.min()), int(rows.min()), int(cols.max()) + 1, int(rows.max()) + 1]
    return Truth(mask, ids, objects)


class _Server:
    """Static files plus one WebSocket client, on a background event loop."""

    def __init__(self, host: str, port: int, on_message: Callable[[dict, bytes], None]) -> None:
        self._host, self._port = host, port
        self._on_message = on_message
        self._client: ServerConnection | None = None
        self._loop = asyncio.new_event_loop()
        self._stop = asyncio.Event()
        self.connected = threading.Event()
        self.pages = 0                    # counts connections, so a reload is noticed
        self._ready: Future[int] = Future()
        self._thread = threading.Thread(target=self._run, name="sim-server", daemon=True)
        self._thread.start()
        self.port = self._ready.result(timeout=10)  # re-raises "address in use"

    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._main())
        except Exception as error:  # noqa: BLE001 - handed to the waiting caller
            if not self._ready.done():
                self._ready.set_exception(error)
            else:
                log.exception("sim server crashed")
        finally:
            self._loop.close()

    async def _main(self) -> None:
        async with serve(self._handle, self._host, self._port, process_request=self._route,
                         max_size=8 * 2**20, compression=None, ping_interval=None,
                         close_timeout=1) as server:
            port = server.sockets[0].getsockname()[1]
            self._origins = {f"http://{name}:{port}" for name in (self._host, "127.0.0.1", "localhost")}
            self._hosts = {origin.removeprefix("http://") for origin in self._origins}
            self._ready.set_result(port)
            await self._stop.wait()

    def _route(self, _: ServerConnection, request: Request) -> Response | None:
        """Answer plain HTTP; return None to let a WebSocket handshake proceed.

        Any website open in the user's browser could try to talk to this port.
        Checking Host (DNS rebinding) and Origin (cross-site) keeps them out.
        """
        if request.headers.get("Host") not in self._hosts:
            return _response(HTTPStatus.FORBIDDEN, b"unknown host")
        path = unquote(urlsplit(request.path).path)
        if path == "/ws":
            if request.headers.get("Origin") not in self._origins:
                return _response(HTTPStatus.FORBIDDEN, b"cross-origin connection refused")
            return None
        file = (WEB_ROOT / path.lstrip("/")).resolve()
        if file == WEB_ROOT:
            file = WEB_ROOT / "index.html"
        if not file.is_relative_to(WEB_ROOT) or not file.is_file():
            return _response(HTTPStatus.NOT_FOUND, b"not found")
        kind = _MIME.get(file.suffix) or mimetypes.guess_type(file.name)[0] or "application/octet-stream"
        return _response(HTTPStatus.OK, file.read_bytes(), kind)

    async def _handle(self, connection: ServerConnection) -> None:
        # The newest page wins, so that reloading the browser tab just works.
        self._client = connection
        self.pages += 1
        self.connected.set()
        try:
            async for message in connection:
                self._on_message(*_parse(message))
        except ConnectionClosed:
            pass
        finally:
            if self._client is connection:
                self._client = None
                self.connected.clear()

    def send(self, *messages: str | bytes) -> None:
        """Send from any thread; the messages stay in order."""

        async def _send() -> None:
            if self._client is None:
                raise SimError("the game page is not connected (was the tab closed?)")
            for message in messages:
                await self._client.send(message)

        try:
            asyncio.run_coroutine_threadsafe(_send(), self._loop).result(timeout=10)
        except (ConnectionClosed, FutureTimeout) as error:
            raise SimError("lost the connection to the game page") from error

    def close(self) -> None:
        if self._thread.is_alive():
            self._loop.call_soon_threadsafe(self._stop.set)
            self._thread.join(timeout=5)


def _response(status: HTTPStatus, body: bytes, kind: str = "text/plain") -> Response:
    headers = Headers({"Content-Type": kind, "Content-Length": str(len(body)),
                       "Cache-Control": "no-store", "Connection": "close"})
    return Response(status.value, status.phrase, headers, body)


class _HeadlessChrome:
    """A headless Chrome that cannot outlive us.

    Playwright's synchronous API must be used from one thread and refuses to run
    inside an asyncio loop, so the browser gets a thread of its own.
    """

    def __init__(self, url: str, timeout_s: float) -> None:
        self.errors: list[str] = []
        self._quit = threading.Event()
        started: Future[None] = Future()
        self._thread = threading.Thread(target=self._run, args=(url, timeout_s, started),
                                        name="sim-chrome", daemon=True)
        self._thread.start()
        started.result(timeout=timeout_s + 10)

    def _run(self, url: str, timeout_s: float, started: Future[None]) -> None:
        from playwright.sync_api import Error, sync_playwright

        try:
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(
                    executable_path=find_chrome(), headless=True,
                    args=[*GL_FLAGS, "--disable-background-timer-throttling",
                          "--disable-renderer-backgrounding"])
                page = browser.new_page(viewport={"width": 640, "height": 480})
                page.on("pageerror", lambda e: self.errors.append(str(e)))
                page.on("console", lambda m: self.errors.append(m.text) if m.type == "error" else None)
                page.goto(url, timeout=timeout_s * 1000)
                started.set_result(None)
                while not self._quit.is_set():
                    page.wait_for_timeout(100)  # lets playwright deliver events
                browser.close()
        except Error as error:
            message = SimError(f"could not run Chrome: {error}\nInstall Google Chrome, or run "
                               "`playwright install chromium`, or set SIM_CHROME.")
            if started.done():
                self.errors.append(str(error))
            else:
                started.set_exception(message)

    def close(self) -> None:
        self._quit.set()
        self._thread.join(timeout=15)


def open_window(url: str) -> None:
    """Show the page in a window: in Chrome if there is one, else the default browser.

    The game is tested in Chrome only. The new session keeps Ctrl+C in our
    terminal from closing the user's browser.
    """
    if chrome := find_chrome():
        try:
            subprocess.Popen([chrome, "--new-window", url], stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, start_new_session=True)
            return
        except OSError as error:
            log.warning("could not start %s (%s), trying the default browser", chrome, error)
    if not webbrowser.open(url, new=1):
        print(f"Open {url} in a browser.")


class SimBridge:
    """Blocking interface to the game. Use it as a context manager."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8765, lockstep: bool = True,
                 scenario: str = "town", dt: float = 0.1, headless: bool = True,
                 launch_browser: bool = True, seed: int = 0, timeout_s: float = 60.0,
                 wait: bool = True) -> None:
        """``port=0`` picks a free port. ``timeout_s`` limits every wait.

        ``wait=False`` returns before a page is connected; call
        ``wait_for_page`` before ``reset``.
        """
        if not 0.02 <= dt <= 1.0:
            raise ValueError("dt must be between 0.02 and 1.0 s")
        self.scenario, self.seed, self.dt = scenario, seed, dt
        self.lockstep = lockstep
        self._timeout_s = timeout_s
        self._ids = 0
        self._news = threading.Condition()
        self._answers: dict[int, tuple[dict, bytes]] = {}
        self._latest: tuple[dict, bytes] | None = None   # newest unread realtime frame
        self._step_times: deque[float] = deque(maxlen=6)
        self._hinted = False
        self._page = 0                                   # the page that was last reset
        self._chrome: _HeadlessChrome | None = None
        self._server = _Server(host, port, self._receive)
        self.url = f"http://{host}:{self._server.port}/"
        try:
            if launch_browser and headless:
                self._chrome = _HeadlessChrome(self.url + "?headless", timeout_s)
            elif launch_browser:
                open_window(self.url)
            else:
                log.info("waiting for a browser at %s", self.url)
            if wait and not self._server.connected.wait(timeout_s):
                raise SimError(f"no browser connected to {self.url} within {timeout_s:.0f} s."
                               + self._page_errors())
        except BaseException:
            self.close()
            raise

    # -- public API ---------------------------------------------------------

    def wait_for_page(self, timeout_s: float | None = None) -> bool:
        """Block until a page is connected (None = for ever); False on timeout."""
        return self._server.connected.wait(timeout_s)

    def reset(self, scenario: str | None = None, seed: int | None = None) -> Observation:
        """Rebuild the world and return its first frame."""
        self.scenario = scenario or self.scenario
        self.seed = self.seed if seed is None else seed
        if self.scenario not in SCENARIOS:
            raise ValueError(f"unknown scenario {self.scenario!r}, choose from {SCENARIOS}")
        self._page = self._server.pages
        answer = self._ask({"type": "reset", "scenario": self.scenario, "seed": self.seed,
                            "lockstep": self.lockstep})
        with self._news:
            self._step_times.clear()
            self._latest = None  # realtime frames so far may show the previous world
        return self._observation(*answer)

    def step(self, command: ControlCommand) -> Observation:
        """Apply a command and return what the car sees next."""
        message = {"type": "step", "command": asdict(command), "dt": self.dt}
        if self.lockstep:
            return self._observation(*self._ask(message))
        self._check_rate()
        self._check_page()
        self._server.send(json.dumps(message))
        return self._observation(*self._wait(self._take_latest))

    def truth(self) -> Truth:
        """Ground-truth mask and boxes for the current frame. For evaluation only."""
        header, png = self._ask({"type": "truth"})
        return _decode_truth(png, header["objects"])

    def push_overlay(self, img_bgr: np.ndarray, info: dict | None = None) -> None:
        """Show an annotated picture (and a few values) in the game's corner."""
        ok, jpeg = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            raise ValueError("overlay could not be encoded")
        self._server.send(json.dumps({"type": "overlay", "info": info or {}}), jpeg.tobytes())

    def close(self) -> None:
        """Stop Chrome and the server. Safe to call twice."""
        if self._chrome:
            self._chrome.close()
            self._chrome = None
        self._server.close()

    def __enter__(self) -> SimBridge:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _check_rate(self) -> None:
        """Realtime only: say once if this computer is too slow for it."""
        times = self._step_times
        times.append(time.monotonic())
        if self._hinted or len(times) < times.maxlen:
            return
        rate = (len(times) - 1) / max(times[-1] - times[0], 1e-6)
        if rate < MIN_REALTIME_HZ:
            self._hinted = True
            log.warning("Only %.1f commands per second: too slow for realtime driving. Use lockstep "
                        "mode (SimBridge(lockstep=True)), where the game waits for each command.", rate)

    # -- plumbing -----------------------------------------------------------

    def _receive(self, header: dict, picture: bytes) -> None:
        """Called on the server thread for each message from the game."""
        with self._news:
            if header.get("id") is None:
                self._latest = (header, picture)  # an unread older frame is stale: drop it
            else:
                self._answers[header["id"]] = (header, picture)
            self._news.notify_all()

    def _take_latest(self) -> tuple[dict, bytes] | None:
        latest, self._latest = self._latest, None
        return latest

    def _ask(self, message: dict) -> tuple[dict, bytes]:
        """Send a request and wait for the answer with the same id."""
        self._check_page()
        self._ids += 1
        request_id = self._ids
        self._server.send(json.dumps({**message, "id": request_id}))
        header, picture = self._wait(lambda: self._answers.pop(request_id, None))
        if header["type"] == "error":
            raise SimError(f"the game reported: {header['error']}")
        return header, picture

    def _wait(self, take: Callable[[], tuple[dict, bytes] | None]) -> tuple[dict, bytes]:
        deadline = time.monotonic() + self._timeout_s
        with self._news:
            while True:
                self._check_page()
                if (result := take()) is not None:
                    return result
                if not self._server.connected.is_set():
                    raise SimError("the game page went away." + self._page_errors())
                left = deadline - time.monotonic()
                if left <= 0:
                    raise SimError(f"the game did not answer within {self._timeout_s:.0f} s."
                                   + self._page_errors())
                self._news.wait(min(left, 0.5))

    def _check_page(self) -> None:
        """A page that was just opened has no world yet: it needs a reset first."""
        if self._server.pages != self._page:
            raise SimError("the game page was reloaded; reset it before driving on.")

    def _page_errors(self) -> str:
        errors = self._chrome.errors if self._chrome else []
        return "".join(f"\n  browser: {e}" for e in errors[-5:])

    @staticmethod
    def _observation(header: dict, jpeg: bytes) -> Observation:
        frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        return Observation(frame, EgoState(**header["ego"]), header["gt"], header["done"],
                           header["manual"], header["episode"])
