"""Admit the fresh HUGSIM phases without releasing prospective targets."""

import argparse
import json
import os
from pathlib import Path
import subprocess

from node import LOGS, MARKER, ROOT, ROSTER, STUDY


PREFIX = "icml27-blind-fresh"
POOL = Path("/mnt/workspace/compute-pool/bin/pool")
PROBE = PREFIX + "-node-verify"


def submit(mode):
    directory = ROOT / "src/fresh_menus"
    prepare = (("train", 3, 96, 768, PROBE), ("test-public", 4, 96, 768, PROBE),
               ("test-truth", 5, 80, 640, PREFIX + "-test-public"))
    for stage, priority, cpus, mem, after in prepare:
        if mode != "all" and mode != stage:
            continue
        task = PREFIX + "-" + stage
        out = LOGS / ("pool-" + stage + ".json")
        if out.exists():
            print(task, "already admitted", flush=True)
            continue
        args = [str(POOL), "submit", "--id", task, "--group", PREFIX, "--gpus", "16",
                "--cpus", str(cpus), "--mem-gb", str(mem), "--priority", str(priority), "--cwd", str(ROOT),
                "--label", "mode=production", "--require-path", str(MARKER),
                "--timeout-seconds", "14400", "--stall-seconds", "3600", "--after", after,
                "--env", "PYTHONDONTWRITEBYTECODE=1"]
        if stage == "test-truth":
            args.extend(("--require-status", str(ROOT / "results/fresh-menus/public/test/ACCEPTED.json") + "=accepted",
                         "--require-status", str(ROOT / "inputs/learning/PREDICTIONS_LOCK.json") + "=accepted"))
        for source in (directory / "node.py", directory / "pipeline.py", directory / "run.sh", ROSTER,
                       *(STUDY / "src" / name for name in (
                           "hug_candidates.py", "hug_board.py", "hug_truth.py", "hug_geometry.py", "hug_runner.py"))):
            args.extend(("--code", str(source)))
        args.extend(("--", "{python}", "-B", "src/fresh_menus/node.py", stage))
        result = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, check=True)
        data = json.loads(result.stdout)
        if data["id"] != task:
            raise ValueError("Pool returned another task identity")
        with out.open("x") as f:
            f.write(result.stdout)
        print(task, data["resources"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("all", "train", "test-public", "test-truth"))
    submit(parser.parse_args().mode)
