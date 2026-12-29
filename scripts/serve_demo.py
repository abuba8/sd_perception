"""Keep the self-driving demo ready at http://127.0.0.1:8765/.

    python scripts/serve_demo.py                      # then open the address
    python scripts/serve_demo.py --scenario highway

Unlike ``drive.py`` this opens no window and does not end with the drive. Each
time the page is opened or reloaded, the networks start driving; closing the tab
pauses them. Ctrl+C stops the server. Only this computer can reach it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from control.closed_loop import Perceive, VisionPerception, drive_episode  # noqa: E402
from control.controller import DrivingController  # noqa: E402
from control.recording import picture  # noqa: E402
from perception.types import ControlCommand  # noqa: E402
from sim.bridge import SCENARIOS, SimBridge, SimError  # noqa: E402


def drive_page(sim: SimBridge, perceive: Perceive) -> None:
    """Drive the open page, route after route, until it goes away (``SimError``)."""
    observation = sim.reset()
    while True:
        for step in drive_episode(sim, perceive, DrivingController(), observation,
                                  realtime=not sim.lockstep):
            observation = step.observation
            sim.push_overlay(picture(step, getattr(perceive, "camera", None)),
                             {"mode": step.command.mode})
        # Route complete or collision: stand still until R or 1-4 builds a new world.
        while observation.done:
            observation = sim.step(ControlCommand(brake=1.0))


def serve(sim: SimBridge, perceive: Perceive) -> None:
    """Drive every page that connects, one after the other, for ever."""
    while True:
        sim.wait_for_page()
        print("Page opened: the networks are driving.", flush=True)
        try:
            drive_page(sim, perceive)
        except SimError as error:
            print(f"Paused: {error}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenario", choices=SCENARIOS, default="town")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", default="auto", help="auto, mps, cuda or cpu")
    parser.add_argument("--lockstep", action="store_true",
                        help="slow computer: the game waits for every decision")
    args = parser.parse_args()

    print("Loading the networks ...", flush=True)
    perceive = VisionPerception(args.device)
    try:
        with SimBridge(port=args.port, scenario=args.scenario, seed=args.seed,
                       lockstep=args.lockstep, launch_browser=False, wait=False) as sim:
            print(f"Ready: open {sim.url}  (Ctrl+C to stop)", flush=True)
            serve(sim, perceive)
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
