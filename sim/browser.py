"""Find Chrome and the flags it needs to draw WebGL with or without a GPU."""

from __future__ import annotations

import os
import platform
import shutil
from pathlib import Path

_MAC_CHROMES = (
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
)
_LINUX_CHROMES = ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser")


def has_gpu() -> bool:
    """Every Mac has a GPU; on Linux look for a render node."""
    return platform.system() == "Darwin" or any(Path("/dev/dri").glob("renderD*"))


def _gl_flags() -> list[str]:
    if has_gpu():
        return ["--ignore-gpu-blocklist"]
    # SwiftShader is Chrome's software WebGL. New versions refuse to use it
    # unless told that the page is trusted, which ours is.
    return ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]


GL_FLAGS = _gl_flags()
if hasattr(os, "geteuid") and os.geteuid() == 0:
    GL_FLAGS.append("--no-sandbox")  # Chrome refuses its sandbox when run as root


def find_chrome() -> str | None:
    """Path of an installed Chrome-like browser; None = use playwright's own.

    The environment variable ``SIM_CHROME`` overrides the search.
    """
    override = os.environ.get("SIM_CHROME")
    if override:
        return override
    if platform.system() == "Darwin":
        return next((path for path in _MAC_CHROMES if Path(path).exists()), None)
    return next((path for name in _LINUX_CHROMES if (path := shutil.which(name))), None)
