"""Let the networks drive the car in the game.

    python scripts/drive.py                                   # opens a browser window
    python scripts/drive.py --scenario highway
    python scripts/drive.py --headless --lockstep --record outputs/town.mp4

Realtime (default) follows the wall clock, so perception has to keep up: fine on
a Mac or a GPU. On a slow computer use --lockstep: the game waits for every
decision, and the drive is slow to watch but just as good.

In the browser window: M takes the wheel (arrow keys), R restarts, 1-4 choose a
road, C changes the camera. Ctrl+C here ends the drive.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from control.closed_loop import Step, VisionPerception, drive_episode  # noqa: E402
from control.controller import DrivingController  # noqa: E402
from control.recording import CsvLog, VideoLog, picture  # noqa: E402


def status_line(step: Step, rate_hz: float) -> str:
    """What the driver is doing, on one console line."""
    command, ego = step.command, step.observation.ego
    pedal = f"brake {command.brake:.2f}" if command.brake > 0 else f"gas {command.throttle:.2f}"
    text = (f"{ego.timestamp_s:6.1f} s  {ego.speed_mps * 3.6:5.1f} km/h  steer {command.steer:+.2f}  "
            f"{pedal:<11} {rate_hz:4.1f} Hz  {command.mode}: {command.reason}")
    return text[:110].ljust(110)


def main() -> None:
    from sim.bridge import SCENARIOS, SimBridge, SimError

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenario", choices=SCENARIOS, default="town")
    parser.add_argument("--seed", type=int, default=0)
    timing = parser.add_mutually_exclusive_group()
    timing.add_argument("--realtime", dest="lockstep", action="store_false", default=False,
                        help="the game follows the clock (default)")
    timing.add_argument("--lockstep", dest="lockstep", action="store_true",
                        help="the game waits for every decision")
    parser.add_argument("--headless", action="store_true", help="no window")
    parser.add_argument("--record", type=Path, help="write the annotated camera view to this mp4")
    parser.add_argument("--telemetry", type=Path, default=ROOT / "outputs" / "drive.csv",
                        help="CSV log of what was seen and done")
    parser.add_argument("--device", default="auto", help="auto, mps, cuda or cpu")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--max-seconds", type=float, help="stop after this much game time")
    args = parser.parse_args()

    print("Loading the networks ...")
    perceive = VisionPerception(args.device)
    csv_log = CsvLog(args.telemetry)
    video = VideoLog(args.record, fps=10.0) if args.record else None
    rate_hz, last_t = 0.0, None
    try:
        with SimBridge(port=args.port, lockstep=args.lockstep, scenario=args.scenario,
                       headless=args.headless, seed=args.seed) as sim:
            first = sim.reset()
            print(f"Driving {args.scenario} at {sim.url}  (Ctrl+C to stop)")
            for step in drive_episode(sim, perceive, DrivingController(), first,
                                      realtime=not args.lockstep):
                t = step.observation.ego.timestamp_s
                if last_t is not None and t > last_t:
                    rate_hz += 0.1 * (1.0 / (t - last_t) - rate_hz)
                last_t = t
                view = picture(step, perceive.camera)
                csv_log.add(step)
                if video:
                    video.add(view)
                if not args.headless:
                    sim.push_overlay(view, {"mode": step.command.mode, "Hz": f"{rate_hz:.0f}"})
                print("\r" + status_line(step, rate_hz), end="", flush=True)
                if args.max_seconds and t - first.ego.timestamp_s > args.max_seconds:
                    break
            print("\nEnd of the drive.")
    except KeyboardInterrupt:
        print("\nStopped.")
    except SimError as error:
        sys.exit(f"\n{error}")
    finally:
        csv_log.close()
        if video:
            video.close()
        print(f"Telemetry: {args.telemetry}" + (f"\nVideo: {args.record}" if video else ""))


if __name__ == "__main__":
    main()
