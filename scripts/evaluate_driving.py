"""Drive scenarios in lockstep and score them against the game's ground truth.

    python scripts/evaluate_driving.py                            # vision, all scenarios
    python scripts/evaluate_driving.py --perception oracle        # debugging: perfect eyes
    python scripts/evaluate_driving.py --scenarios town --seeds 7 --record outputs/eval

``vision`` is the real system: pixels and a speedometer. ``oracle`` replaces the
networks by ground truth and exists only to tell control errors from perception
errors. Only the scorer reads ground truth in vision mode.

Writes reports/driving.md and reports/driving.json after every run, so a long
batch can be interrupted: start the same command again and it skips the runs that
are already there. A run counts as done only if it used the same settings, the
same weight files and the same code; --overwrite repeats it anyway. --record adds an annotated
video and a CSV log per run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
import traceback
from collections.abc import Iterable
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from control.closed_loop import (SIM_CAMERA, OraclePerception, OracleSim, Perceive,  # noqa: E402
                                 Sim, VisionPerception, drive_episode)
from control.controller import DrivingController  # noqa: E402
from control.recording import DriveRecorder  # noqa: E402
from control.scoring import DriveScore, Scorer  # noqa: E402
from perception.geometry import CameraModel  # noqa: E402

STUCK_S = 40.0           # longer than any red light in the game
ATTEMPTS = 2             # a lost browser is worth one more try
WEIGHT_FILES = ("detector.pt", "segmentation.pt", "sign_detector.pt", "sign_classifier.pt")
COLUMNS = [              # (heading, how to print a DriveScore)
    ("scenario", lambda r: r["scenario"]),
    ("seed", lambda r: str(r["seed"])),
    ("ended by", lambda r: r["ended_by"]),
    ("route", lambda r: f"{r['completion']:.0%}"),
    ("mean km/h", lambda r: f"{3.6 * r['mean_speed_mps']:.0f}"),
    ("lateral RMS / max (m)", lambda r: f"{r['lateral_rms_m']:.2f} / {r['lateral_max_m']:.2f}"),
    ("out of lane (s)", lambda r: f"{r['out_of_lane_s']:.1f}"),
    ("collisions", lambda r: str(r["collisions"])),
    ("stop signs run", lambda r: f"{r['stop_sign_violations']} of {r['stop_signs']}"),
    ("red lights run", lambda r: f"{r['red_light_violations']} of {r['lights']}"),
    ("speeding (s)", lambda r: f"{r['speeding_s']:.1f}"),
    ("jerk RMS (m/s3)", lambda r: f"{r['jerk_rms_mps3']:.1f}"),
    ("emergency brakes", lambda r: str(r["emergency_brakes"])),
]
CODE_FOLDERS = ("control", "perception", "sim", "configs", "scripts/evaluate_driving.py")


def weights_fingerprint() -> str:
    """Short hash of the weight files: tells results of different models apart."""
    digest = hashlib.sha256()
    for name in WEIGHT_FILES:
        path = ROOT / "weights" / name
        digest.update(path.read_bytes() if path.exists() else b"missing")
    return digest.hexdigest()[:10]


def code_version() -> str:
    """Last commit that touched the code. Uncommitted changes add their own hash, so
    neither they nor a commit to the documentation can confuse a resumed batch."""
    def git(*args: str) -> str:
        done = subprocess.run(["git", *args, "--", *CODE_FOLDERS], cwd=ROOT, text=True,
                              capture_output=True, check=False)
        return done.stdout.strip()

    commit = git("log", "-1", "--format=%h") or "unknown"
    changes = git("diff", "HEAD")
    if changes:
        commit += "+dirty." + hashlib.sha256(changes.encode()).hexdigest()[:6]
    return commit


def run_episode(sim: Sim, perceive: Perceive, scenario: str, seed: int, perception: str,
                max_seconds: float, perception_every: int = 1,
                recorder: DriveRecorder | None = None) -> DriveScore:
    """Drive one scenario to its end and score it."""
    first = sim.reset(scenario, seed)
    started = first.ego.timestamp_s
    scorer = Scorer(scenario, seed, perception)
    furthest, furthest_t, ended_by = -math.inf, started, "stopped by user"
    for step in drive_episode(sim, perceive, DrivingController(), first,
                              perception_every=perception_every):
        gt, t = step.observation.gt, step.observation.ego.timestamp_s
        lane = step.scene.ego_lane
        scorer.add(gt, step.observation.ego.speed_mps, t, step.command.mode,
                   lane is not None and lane.source != "memory", step.perception_s)
        if recorder:
            recorder.add(step)
        if gt["route_progress_m"] > furthest + 1.0:
            furthest, furthest_t = gt["route_progress_m"], t
        if step.observation.done:
            ended_by = "collision" if gt["collision"] else "finished"
        elif t - furthest_t > STUCK_S:
            ended_by = "stuck"
            break
        elif t - started > max_seconds:
            ended_by = "time limit"
            break
    return scorer.result(ended_by)


def settings_of(result: dict) -> tuple:
    """What makes a run a different experiment. Oracle runs use no weights."""
    vision = result["perception"] == "vision"
    return (not vision, result["scenario"], result["seed"], not result["signs"],
            result["perception_every"], result["weights"] if vision else "",
            result.get("code", "unknown"))


def merge(old: Iterable[dict], new: Iterable[dict]) -> list[dict]:
    """New results replace old ones with the same settings."""
    results = {settings_of(r): r for r in [*old, *new]}
    return [results[k] for k in sorted(results)]


def to_markdown(results: list[dict]) -> str:
    """The report. Every number in it comes from the JSON next to it."""
    lines = ["# Closed-loop driving", "",
             "The controller drives the game in lockstep (one command per 0.1 s of game time).",
             "All numbers are measured by the game. An episode ends at the end of the route or",
             "at the first collision. Written by `scripts/evaluate_driving.py`."]
    titles = {"vision": "Vision: camera and speedometer only",
              "oracle": "Oracle: ground truth instead of networks (debugging aid, not a result)"}
    for perception, title in titles.items():
        groups: dict[tuple, list[dict]] = {}
        for r in results:
            if r["perception"] == perception:
                key = (r.get("code", "unknown"), r["weights"], r["signs"], r["perception_every"])
                groups.setdefault(key, []).append(r)
        for (code, weights, signs, every), rows in groups.items():
            lines += ["", f"## {title}", "",
                      f"Code `{code}`, weights `{weights}`, sign reading {'on' if signs else '**off**'}, "
                      f"networks on every {'frame' if every == 1 else f'{every}. frame'}, "
                      f"{sum(r['perception_ms'] for r in rows) / len(rows):.0f} ms per image."]
            lines += _table(rows)
    return "\n".join(lines) + "\n"


def _table(rows: list[dict]) -> list[str]:
    lines = ["", "| " + " | ".join(name for name, _ in COLUMNS) + " |",
             "|" + "---|" * len(COLUMNS)]
    lines += ["| " + " | ".join(show(r) for _, show in COLUMNS) + " |" for r in rows]
    finished = [r for r in rows if r["ended_by"] == "finished"]
    legal = sum(not r["stop_sign_violations"] and not r["red_light_violations"] for r in finished)
    return lines + ["", f"Finished: {len(finished)} of {len(rows)} runs, {legal} of them without "
                    "running a stop sign or red light."]


def save(results: list[dict], report: Path) -> None:
    """Write both report files. The JSON is replaced in one step, never half written."""
    report.parent.mkdir(parents=True, exist_ok=True)
    temporary = report.with_suffix(".json.tmp")
    temporary.write_text(json.dumps({"runs": results}, indent=1) + "\n")
    temporary.replace(report.with_suffix(".json"))
    report.with_suffix(".md").write_text(to_markdown(results))


def main() -> None:
    from sim.bridge import SCENARIOS, SimBridge

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--perception", choices=("vision", "oracle"), default="vision")
    parser.add_argument("--signs", choices=("on", "off"), default="on",
                        help="off: do not run the sign networks (vision only)")
    parser.add_argument("--device", default="auto", help="auto, cpu, mps or cuda")
    parser.add_argument("--max-seconds", type=float, default=240.0, help="game time per run")
    parser.add_argument("--perception-every", type=int, default=1,
                        help="run the networks on every n-th frame only (as a slower computer would)")
    parser.add_argument("--record", type=Path, help="folder for a video and CSV log per run")
    parser.add_argument("--report", type=Path, default=ROOT / "reports" / "driving",
                        help="report path without extension")
    parser.add_argument("--overwrite", action="store_true", help="repeat runs already in the report")
    args = parser.parse_args()

    report_json = args.report.with_suffix(".json")
    results = json.loads(report_json.read_text())["runs"] if report_json.exists() else []
    done = set() if args.overwrite else {settings_of(r) for r in results}
    settings = {"perception": args.perception, "code": code_version(), "signs": args.signs == "on",
                "perception_every": args.perception_every,
                "weights": weights_fingerprint() if args.perception == "vision" else ""}
    todo = [(scenario, seed) for seed in args.seeds for scenario in args.scenarios
            if settings_of({**settings, "scenario": scenario, "seed": seed}) not in done]
    print(f"{len(todo)} runs to do, {len(args.seeds) * len(args.scenarios) - len(todo)} "
          "already in the report", flush=True)
    if not todo:
        return
    vision = None
    if args.perception == "vision":
        # With skipped frames, signs already get few looks; do not halve them again.
        vision = VisionPerception(args.device, signs=settings["signs"],
                                  signs_every=2 if args.perception_every == 1 else 1)

    def drive(scenario: str, seed: int) -> dict:
        """One run in a browser of its own, so that a crash cannot spread."""
        started = time.monotonic()
        recorder = None
        if args.record:
            recorder = DriveRecorder(args.record / f"{args.perception}_{scenario}_{seed}",
                                     CameraModel.from_yaml(SIM_CAMERA))
        try:
            with SimBridge(port=0) as bridge:
                if vision:
                    sim, perceive = bridge, vision
                else:
                    sim = OracleSim(bridge)
                    perceive = OraclePerception(sim)
                score = run_episode(sim, perceive, scenario, seed, args.perception,
                                    args.max_seconds, args.perception_every, recorder)
        finally:
            if recorder:
                recorder.close()
        return {**score.as_dict(), **settings, "wall_s": round(time.monotonic() - started, 1)}

    failed = []
    for scenario, seed in todo:
        print(f"[{time.strftime('%H:%M:%S')}] {args.perception} {scenario} seed {seed}", flush=True)
        for attempt in range(1, ATTEMPTS + 1):
            try:
                result = drive(scenario, seed)
            except Exception:                    # noqa: BLE001 - one bad run must not end the batch
                traceback.print_exc()
                print(f"attempt {attempt} of {ATTEMPTS} failed", flush=True)
            else:
                results = merge(results, [result])
                save(results, args.report)
                print(json.dumps(result), flush=True)
                break
        else:
            failed.append(f"{scenario}/{seed}")
    if failed:
        sys.exit(f"no result for {', '.join(failed)}; run the same command again to retry them")


if __name__ == "__main__":
    main()
