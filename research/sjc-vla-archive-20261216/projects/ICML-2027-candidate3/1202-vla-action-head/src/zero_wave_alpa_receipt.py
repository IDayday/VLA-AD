"""Publish coverage-only queue dependencies for the sealed AlpaSim campaign."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

import zero_wave_alpa as alpa


def command(args, mode):
    runner = alpa.protocol.TASK / "src/zero_wave_alpa.py"
    return [sys.executable, "-B", str(runner), mode, "--schedule", str(args.schedule), "--schedule-sha", args.schedule_sha,
            "--output", str(args.output)]


def publish_ready(args, schedule):
    alpa.accepted_wave(args.output, schedule, args.wave, args.schedule_sha)
    folder = alpa.wave_dir(args.output, args.wave)
    stats = alpa.protocol.read(folder / "TIMING.json")
    expected = alpa.wave_expected(schedule, args.wave, args.schedule_sha)
    if stats["episodes"] != expected["episodes"] or stats["wall_seconds"] <= 0:
        raise ValueError("Wave timing and registered coverage do not agree")
    receipt = expected | {"status": "PASS", "wall_seconds": stats["wall_seconds"],
                         "coverage_receipt": alpa.protocol.fingerprint(folder / "COMPLETE.json"),
                         "timing_receipt": alpa.protocol.fingerprint(folder / "TIMING.json")}
    alpa.protocol.write(args.receipt, receipt, immutable=True)
    print(f"PASS AlpaSim wave {args.wave} queue dependency: {expected['episodes']} rollouts", flush=True)


def finalize(args, schedule):
    with (args.output / "final-verifier-process.log").open("a") as private:
        subprocess.run(command(args, "verify"), check=True, stdout=private, stderr=subprocess.STDOUT)
    alpa.protocol.write(args.receipt, {"status": "PASS", "scope": "full", "episodes": schedule["episodes"],
                                     "world": schedule["world"], "plan_sha256": schedule["run"]["plan"]["sha256"],
                                     "schedule_sha256": args.schedule_sha,
                                     "private_acceptance": str(args.output / "VERIFIED.json")}, immutable=True)
    print(f"PASS original AlpaSim verifier: {schedule['episodes']} rollouts. Metric receipt is sealed.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("publish", "run", "verify"))
    parser.add_argument("--defer-first-release", action="store_true")
    parser.add_argument("--wave", type=int)
    for field in ("receipt", "schedule", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--schedule-sha", required=True)
    args = parser.parse_args()
    if ((args.wave is None) != (args.phase == "verify") or
            args.defer_first_release and (args.wave != 1 or args.phase != "run")):
        parser.error("Wave 1 may defer publishing until its measured duration is reviewed")
    os.umask(0o077)
    args.schedule, args.output, args.receipt = map(alpa.protocol.local, (args.schedule, args.output, args.receipt))
    roster = alpa.bound(args.schedule, args.schedule_sha)
    if args.phase == "verify":
        finalize(args, roster)
    else:
        if args.phase == "run":
            subprocess.run([*command(args, "run"), "--wave", str(args.wave)], check=True)
        if args.defer_first_release:
            alpa.accepted_wave(args.output, roster, args.wave, args.schedule_sha)
            print("Wave 1 covered; next wave waits for the measured-duration review", flush=True)
        else:
            publish_ready(args, roster)
