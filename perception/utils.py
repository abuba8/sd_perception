"""Shared utilities: logging, device selection, and timing.

Small helpers used across the project, kept in one place so the package stays
flat. Everything here is dependency-light so other modules can import it freely.
"""

from __future__ import annotations

import logging
import os
import time
from collections import deque
from dataclasses import dataclass, field

# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
_CONFIGURED = False


def get_logger(name: str) -> logging.Logger:
    """Return a logger namespaced under a single ``perception`` root."""
    global _CONFIGURED
    if not _CONFIGURED:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
                datefmt="%H:%M:%S",
            )
        )
        root = logging.getLogger("perception")
        root.addHandler(handler)
        root.setLevel(logging.INFO)
        root.propagate = False
        _CONFIGURED = True
    return logging.getLogger(f"perception.{name.split('.')[-1]}")


_logger = get_logger(__name__)


# --------------------------------------------------------------------------- #
# Device selection (MPS -> CUDA -> CPU, with graceful fallback)
# --------------------------------------------------------------------------- #
def get_device(requested: str = "auto") -> str:
    """Resolve a device string usable by torch / ultralytics.

    "auto" prefers MPS, then CUDA, then CPU. Explicit requests for unavailable
    hardware log a warning and fall back to CPU rather than raising.
    """
    try:
        import torch
    except ImportError:  # pragma: no cover
        _logger.warning("torch not installed; defaulting device to 'cpu'.")
        return "cpu"

    requested = (requested or "auto").lower()
    mps_ok = bool(getattr(torch.backends, "mps", None)) and torch.backends.mps.is_available()
    cuda_ok = torch.cuda.is_available()

    if requested == "auto":
        return "mps" if mps_ok else ("cuda" if cuda_ok else "cpu")
    if requested == "mps":
        if mps_ok:
            return "mps"
        _logger.warning("MPS unavailable. Falling back to CPU.")
        return "cpu"
    if requested.startswith("cuda"):
        if cuda_ok:
            return requested
        _logger.warning("CUDA unavailable. Falling back to CPU.")
        return "cpu"
    return "cpu"


def choose_cpu_threads(requested: int = 0) -> int:
    """How many threads the networks should use on a CPU; 0 = decide here.

    More is not always faster. A network's threads wait for each other after
    every layer, so if another program occupies one core, all threads stand
    still until the last one gets its turn. On a busy 2-core machine two threads
    ran 15x slower than one. Hence only idle cores are used, and at most 4: small
    networks gain little beyond that. OMP_NUM_THREADS, if set, wins over the guess.
    """
    if requested > 0:
        return requested
    if os.environ.get("OMP_NUM_THREADS", "").isdigit():
        return max(1, int(os.environ["OMP_NUM_THREADS"]))
    cores = os.cpu_count() or 1
    busy = os.getloadavg()[0] if hasattr(os, "getloadavg") else 0.0  # absent on Windows
    return max(1, min(4, round(cores - busy)))


# --------------------------------------------------------------------------- #
# Timing / FPS
# --------------------------------------------------------------------------- #
class Stopwatch:
    """Context manager recording elapsed wall-clock time in milliseconds."""

    def __init__(self) -> None:
        self.elapsed_ms: float = 0.0
        self._start: float = 0.0

    def __enter__(self) -> "Stopwatch":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc: object) -> None:
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000.0


@dataclass
class RollingFPS:
    """Rolling FPS estimate over a fixed window of per-frame durations (ms)."""

    window: int = 30
    _durations_s: deque[float] = field(default_factory=lambda: deque(maxlen=30))

    def __post_init__(self) -> None:
        self._durations_s = deque(maxlen=max(1, self.window))

    def update(self, duration_ms: float) -> float:
        self._durations_s.append(max(1e-6, duration_ms / 1000.0))
        return self.value

    @property
    def value(self) -> float:
        if not self._durations_s:
            return 0.0
        mean_s = sum(self._durations_s) / len(self._durations_s)
        return 1.0 / mean_s if mean_s > 0 else 0.0
