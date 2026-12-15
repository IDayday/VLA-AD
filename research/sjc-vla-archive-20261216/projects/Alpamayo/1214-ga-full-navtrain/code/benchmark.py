"""Validate the selected model on one card, then evaluate its complete benchmark."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from assets import ROOT, read


def run(kind, choice, output):
    selected = read(choice)
    inertial = selected["model"] == "ga2-ec"
    same_bank = None
    mode = []
    if kind == "navsafe":
        cmd = [sys.executable, "-B", ROOT / "code/navsafe.py"]
    elif kind == "navhard" and selected["model"] in ("ga2", "ga2-ec"):
        cmd = ["/bin/bash", ROOT / "inertial/cross.sh", "navhard_runner"]
        if not inertial:
            mode = ["--base"]
        else:
            ga2 = read(ROOT / "records/ga2-selected.json")
            if ga2["checkpoint_sha256"] == selected["checkpoint_sha256"]:
                same_bank = ROOT / "runs/benchmarks/ga2/navhard"
    elif inertial:
        cmd = ["/bin/bash", ROOT / "inertial/cross.sh"]
        cmd.extend(["closed_runner", kind])
    elif kind == "navhard":
        cmd = ["/bin/bash", ROOT / "benchmarks/navhard_run.sh"]
    else:
        cmd = ["/bin/bash", ROOT / "benchmarks/closed_loop.sh", kind]
    env = dict(os.environ)
    smoke = output.with_name(output.name + "-smoke")
    if same_bank:
        smoke_args = ["--reuse", same_bank.with_name(same_bank.name + "-smoke")]
        smoke_env = env
    else:
        devices = env["CUDA_VISIBLE_DEVICES"].split(",")
        assert len(devices) == len(set(devices)) == 16 and all(devices)
        smoke_args = mode
        smoke_env = dict(env, CUDA_VISIBLE_DEVICES=devices[0])
    subprocess.run([*cmd, choice, smoke, "--smoke", *smoke_args], cwd=ROOT, env=smoke_env, check=True)
    ack = read(smoke / "accepted.json")
    assert (ack["status"], ack["seed"], ack["checkpoint_sha256"]) == (
        "PASS", selected["seed"], selected["checkpoint_sha256"])
    reuse = ["--reuse", same_bank] if same_bank else []
    subprocess.run([*cmd, choice, output, *mode, *reuse], cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("navhard", "hugsim", "alpasim", "navsafe"))
    parser.add_argument("choice", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.kind, args.choice.resolve(), args.output.resolve())
