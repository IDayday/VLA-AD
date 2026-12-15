"""Watch the public task group and promote the accepted 48-card short run."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from screen import STAGE, read, write
from submit import MAIN, POOL, acceptance

sys.path.insert(0, str(POOL))
from poollib.common import Pool, stamp
from poollib.monitor import snapshot


def observe(run, *, training_only=False, evaluations_only=False):
    name = f"edge1210-mixed-{run.name}"
    pool = Pool(MAIN)
    previous = None
    while True:
        state = snapshot(pool, name, 180)
        tasks = state["tasks"]
        if training_only:
            tasks = [task for task in tasks if task["id"].endswith(("-r0", "-r1", "-r2"))]
        if evaluations_only:
            tasks = [task for task in tasks if "-navtest-e" in task["id"]]
        ids = {task["id"] for task in tasks}
        assigned = ids | {task["node"] for task in tasks if task.get("node")}
        alerts = [row for row in state["alerts"] if row["subject"] in assigned]
        if alerts and any(task["status"] in ("FAILED", "EXPIRED", "INVALID") for task in tasks):
            raise RuntimeError(f"Public task group {name} requires attention: {alerts}")
        current = dict(group=name, tasks=tasks, alerts=alerts)
        if current != previous:
            record = dict(time=stamp(), **current)
            print(json.dumps(record), flush=True)
            write(run / ("pool-eval-live.json" if evaluations_only else "pool-live.json"), record)
            previous = current
        if tasks and all(task["status"] == "COMPLETE" for task in tasks):
            return
        time.sleep(25)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("smoke", type=Path)
    parser.add_argument("formal", type=Path)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--training-only", action="store_true")
    selection.add_argument("--evaluations-only", action="store_true")
    args = parser.parse_args()
    if not (args.formal / "start.json").is_file():
        observe(args.smoke, training_only=True)
        proof = acceptance(args.smoke)
        write(args.smoke / "accepted.json", proof)
        jobs = read(args.smoke / "cluster.json")["job_ids"]
        command = [sys.executable, "-B", STAGE / "code/submit.py", "formal", args.formal.name,
                   "--jobs", *jobs, "--multicard-trial", args.smoke, "--submit"]
        subprocess.run(list(map(str, command)), check=True)
    observe(args.formal, training_only=args.training_only, evaluations_only=args.evaluations_only)


if __name__ == "__main__":
    main()
