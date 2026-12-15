"""Run the registered NavHard replication, reducing concurrency after a worker-pool loss."""

from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys


TASK = Path(__file__).resolve().parents[2]
DRIVERS = {"src/edge_full_support/replicate_scale.py", "src/edge_proposals/generator_replication.py"}


def main(args):
    if not args or args[0] not in DRIVERS or args[1:2] != ["score"]:
        raise ValueError("Expected a registered score driver")
    if "--workers" in args or args[args.index("--protocol") + 1] != "navhard" or args[args.index("--split") + 1] != "NAVHARD":
        raise ValueError("Only a full NavHard replay can use these worker settings")
    task_id = os.environ["COMPUTE_POOL_TASK"]
    if not task_id.startswith("c4-edge-1204-") or Path(task_id).name != task_id:
        raise ValueError("Expected this project's assigned public task")
    dst = TASK / "runtime" / "replication-navhard-logs" / task_id
    dst.mkdir(parents=True, exist_ok=True)
    for workers in (20, 12, 6):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        log = dst / f"{stamp}-{workers}.log"
        print(f"Starting native replay with {workers} workers. Output: {log}", flush=True)
        with log.open("x") as stream:
            result = subprocess.run([sys.executable, "-Bu", *args, "--workers", str(workers)],
                                    cwd=TASK, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode == 0:
            return
        with log.open(errors="replace") as stream:
            lost_pool = any("concurrent.futures.process.BrokenProcessPool" in line for line in stream)
        if not lost_pool:
            raise RuntimeError(f"Native evaluation failed. See {log}")
    raise RuntimeError(f"Native worker pools failed at all three sizes. See {dst}")


if __name__ == "__main__":
    main(sys.argv[1:])
