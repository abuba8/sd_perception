"""Rebuild sim/web/assets/ from the original downloads (only needed to change them).

The game ships small, uniform GLB files. This tool documents exactly how they
were made. ``--src`` must hold the downloads listed in sim/web/assets/CREDITS.md:

    three/      npm package three
    ez/package  npm package @dgreenheck/ez-tree
    gz/         git clone osrf/gazebo_models
    md/assets   MetaDrive release 0.4.3 assets.zip
    rb/         Microsoft Rocketbox: <Avatar>/<Avatar>.fbx, *_color.png, *_walk*.fbx

    python -m sim.tools.convert_assets --src ~/simassets [--only suv man]
"""

from __future__ import annotations

import argparse
import base64
import functools
import io
import json
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

from sim.browser import GL_FLAGS, find_chrome

OUT = Path(__file__).resolve().parents[1] / "web" / "assets"
PAGE = Path(__file__).with_suffix(".html")

GZ, MD = "/gz", "/md/assets/models"
Z_UP = {"front": [0, -1, 0], "up": [0, 0, 1]}


# Body colours, sRGB. The first colour of each car in SKINS goes into its GLB,
# the game loads the others when a scenario asks for them.
PAINT = {"white": (228, 229, 228), "silver": (158, 163, 168), "grey": (88, 93, 98),
         "black": (34, 35, 38), "blue": (42, 70, 122), "red": (146, 28, 26)}
SKINS = {"hatchback": ("hatchback/materials/textures/hatchback.png", ["red", "silver", "blue"]),
         "suv": ("suv/materials/textures/suv.png", ["grey", "black", "white"]),
         "sedan": ("prius_hybrid/materials/textures/Hybrid.png", ["silver", "blue", "black"]),
         "bus": ("bus/materials/textures/bus.png", ["white"])}


def paint_skin(source: Path, colour: str) -> Image.Image:
    """Colour a car texture. Its alpha channel marks the painted body panels."""
    rgba = np.asarray(Image.open(source).convert("RGBA")).astype(np.float32)
    rgb, mask = rgba[..., :3], rgba[..., 3:] / 255.0
    painted = rgb * (np.array(PAINT[colour], np.float32) / 255.0)
    # The rest is glass, lamps and plastic. Its glass is far too pale: real car
    # windows look nearly black from outside, so darken whatever has no colour.
    colourless = rgb.max(-1, keepdims=True) - rgb.min(-1, keepdims=True) < 40
    other = np.where(colourless, rgb * 0.38, rgb)
    out = painted * mask + other * (1 - mask)
    return Image.fromarray(out.clip(0, 255).astype(np.uint8)).resize((512, 512), Image.LANCZOS)


def _gazebo(folder: str, mesh: str, length: float, textures: dict[str, str]) -> dict:
    base = f"{GZ}/{folder}/materials/textures"
    return {"url": f"{GZ}/{folder}/meshes/{mesh}", "length": length, **Z_UP,
            "textures": {name: file if file.startswith("/") else f"{base}/{file}"
                         for name, file in textures.items()}}


def _wheels(folder: str, x: float, front: float, rear: float, y: float) -> list[list]:
    """Four wheels at +-x across and height y; the MetaDrive models face -Z."""
    tyre = f"{MD}/{folder}/right_tire"
    return [[f"{tyre}_front.gltf", x, y, -front, False], [f"{tyre}_front.gltf", -x, y, -front, True],
            [f"{tyre}_back.gltf", x, y, rear, False], [f"{tyre}_back.gltf", -x, y, rear, True]]


CARS = {
    "hatchback": _gazebo("hatchback", "hatchback.obj", 4.1,
                         {"Hatchback": "/skins/hatchback_red.jpg", "Wheels3": "wheels3.png"}),
    "suv": _gazebo("suv", "suv.obj", 4.5, {"SUV_Body": "/skins/suv_grey.jpg", "SUV_Wheels": "wheels_01.png"})
           | {"front": [0, 1, 0]},
    "sedan": _gazebo("prius_hybrid", "Hybrid.obj", 4.5,
                     {"Hybrid": "/skins/sedan_silver.jpg", "Wheels3": "Wheels3.png",
                      "Hybrid_Interior": "Hybrid_Interior.png"}),
    "bus": _gazebo("bus", "bus.obj", 11.5, {"Bus": "/skins/bus_white.jpg"}),
    "ambulance": _gazebo("ambulance", "ambulance.obj", 6.2, {"Ambulance": "ambulance.png"}),
    "pickup": {**_gazebo("pickup", "pickup.dae", 5.3,
                         {"Pickup": "pickup_diffuse.jpg", "Pickup_Wheels": "wheels2.jpg"}),
               "front": [0, 0, -1], "up": [0, 1, 0]},
    "coupe": {"url": f"{MD}/130/vehicle.gltf", "length": 4.45, "front": [0, 0, -1], "up": [0, 1, 0],
              "bodyOffset": [0, 0.1, 0.05], "wheels": _wheels("130", 0.76, 1.285, 1.203, 0.42)},
}


def _avatar(name: str, prefix: str) -> dict:
    base = f"/rb/{name}"
    return {"fbx": f"{base}/{name}.fbx", "turn": 1.5708,
            "textures": {k: f"{base}/{prefix}_{k}_color.png" for k in ("body", "head", "opacity")}}


PEOPLE = {
    "walker": {"gltf": f"{MD}/pedestrian/scene.gltf", "height": 1.82, "turn": 1.5708},
    "woman": {**_avatar("Female_Adult_08", "f008"), "walk": "/rb/f_walk_neutral_01.fbx", "height": 1.70},
    "man": {**_avatar("Male_Adult_08", "m014"), "walk": "/rb/m_walk_neutral_01.fbx", "height": 1.80},
}

CYCLIST = {
    **_avatar("Male_Adult_07", "m013"), "riderScale": 0.01,
    "bicycle": f"{MD}/bicycle/scene.gltf", "bikeFront": [1, 0, 0],
    "drop": ["Bicycle-Chain", "Bicycle-Gear"],  # 1 cm detail, thousands of triangles
    "hip": [-0.28, 1.0, 0], "lean": 0.45,
    "foot": {"R": [0.0, 0.2, 0.13], "L": [0.02, 0.45, -0.13]},
    "hand": {"R": [0.36, 1.08, 0.25], "L": [0.36, 1.08, -0.25]},
}

TREES = {
    "oak": {"preset": "Oak Medium", "seed": 11},
    "ash": {"preset": "Ash Medium", "seed": 5},
    "aspen": {"preset": "Aspen Medium", "seed": 3},
    "pine": {"preset": "Pine Medium", "seed": 8},
    "bush": {"preset": "Bush 1", "seed": 2},
}


class _Handler(SimpleHTTPRequestHandler):
    def translate_path(self, path: str) -> str:
        if path == "/convert.html":
            return str(PAGE)
        if path.startswith("/skins/"):
            return str(OUT / path.lstrip("/"))
        return super().translate_path(path)

    def log_message(self, *args) -> None:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", required=True)
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()
    wanted = lambda name: not args.only or name in args.only  # noqa: E731

    server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(_Handler, directory=args.src))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    (OUT / "models").mkdir(parents=True, exist_ok=True)
    (OUT / "trees").mkdir(parents=True, exist_ok=True)

    (OUT / "skins").mkdir(parents=True, exist_ok=True)
    for name, (source, colours) in SKINS.items():
        for colour in colours:
            paint_skin(Path(args.src) / "gz" / source, colour).save(
                OUT / "skins" / f"{name}_{colour}.jpg", quality=88)

    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=find_chrome(), args=GL_FLAGS)
        page = browser.new_page()
        page.on("pageerror", lambda e: print("page error:", e))
        page.goto(f"http://127.0.0.1:{server.server_port}/convert.html")
        page.wait_for_function("window.ready")

        jobs = [("convertCar", CARS), ("convertPerson", PEOPLE), ("convertCyclist", {"cyclist": CYCLIST})]
        for function, table in jobs:
            for name, spec in filter(lambda item: wanted(item[0]), table.items()):
                result = page.evaluate(f"spec => {function}(spec)", {**spec, "name": name})
                data = base64.b64decode(result["glb"])
                (OUT / "models" / f"{name}.glb").write_bytes(data)
                print(f"{name}: {len(data) / 1e3:.0f} kB {result['info']}")

        sizes_file = OUT / "trees" / "trees.json"
        sizes = json.loads(sizes_file.read_text()) if sizes_file.exists() else {}
        for name, spec in filter(lambda item: wanted(item[0]), TREES.items()):
            result = page.evaluate("spec => renderTree(spec)", {**spec, "size": 1024})
            image = Image.open(io.BytesIO(base64.b64decode(result["png"]))).resize((512, 512), Image.LANCZOS)
            image.save(OUT / "trees" / f"{name}.webp", quality=88)
            sizes[name] = round(result["metres"], 2)
            print(f"{name}: {result['metres']:.1f} m")
        sizes_file.write_text(json.dumps(sizes, indent=1) + "\n")
        browser.close()
    server.shutdown()


if __name__ == "__main__":
    main()
