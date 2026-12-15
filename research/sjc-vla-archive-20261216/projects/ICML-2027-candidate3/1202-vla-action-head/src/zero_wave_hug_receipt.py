"""Publish score-free readiness receipts for the bound HUGSIM wave queue."""

import argparse
import os
from pathlib import Path
import subprocess

import zero_wave_hug as wave


def publish_ready(args, roster):
    wave.wave_complete(args.output, roster, args.schedule_sha, args.wave)
    observed = wave.complete_wave(args.output, roster, args.schedule_sha, args.wave)
    body = {"status": "PASS", "wave": args.wave, "pairs": observed["pairs"], "world": observed["world"],
            "scope": "original HUGSIM paired episode coverage", "plan_sha256": observed["plan_sha256"],
            "schedule_sha256": args.schedule_sha,
            "coverage_receipt": wave.protocol.fingerprint(wave.wave_dir(args.output, args.wave) / "COMPLETE.json")}
    wave.protocol.write(args.receipt, body, immutable=True)
    print(f"PASS HUGSIM queue dependency for wave {args.wave}: {body['pairs']} pairs", flush=True)


def invoke(args, phase):
    script = wave.protocol.TASK / "src/zero_wave_hug.sh"
    return ["/bin/bash", str(script), phase, "--schedule", str(args.schedule), "--schedule-sha", args.schedule_sha,
            "--output", str(args.output)]


def finalize(args, roster):
    private_log = args.output / "private-verify.log"
    with private_log.open("a") as stream:
        subprocess.run(invoke(args, "verify"), check=True, stdout=stream, stderr=subprocess.STDOUT)
    acceptance = args.output / "ACCEPTANCE.json"
    status, scope, checksum, count = wave.acceptance_identity(acceptance)
    if (status, scope, checksum, count) != ("PASS_HUGSIM_PAIRED_COVERAGE", "full", roster["plan"]["sha256"], roster["pairs"]):
        raise ValueError("Original HUGSIM full-population verification did not pass")
    wave.protocol.write(args.receipt, {"status": "PASS", "scope": "full", "pairs": count, "world": roster["world"],
                                     "plan_sha256": checksum, "schedule_sha256": args.schedule_sha,
                                     "private_acceptance": str(acceptance)}, immutable=True)
    print(f"PASS original HUGSIM verifier: {count} pairs. Metric receipt is sealed.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("publish", "run", "verify"))
    parser.add_argument("--wave", type=int)
    for key in ("receipt", "schedule", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--schedule-sha", required=True)
    args = parser.parse_args()
    if (args.wave is None) != (args.phase == "verify"):
        parser.error("Pass a wave number for each run/publish and omit it for the final verifier")
    os.umask(0o077)
    args.schedule, args.output, args.receipt = map(wave.protocol.local, (args.schedule, args.output, args.receipt))
    config = wave.bound(args.schedule, args.schedule_sha)
    if args.phase == "verify":
        finalize(args, config)
    else:
        if args.phase == "run":
            subprocess.run([*invoke(args, "run"), "--wave", str(args.wave)], check=True)
        publish_ready(args, config)
