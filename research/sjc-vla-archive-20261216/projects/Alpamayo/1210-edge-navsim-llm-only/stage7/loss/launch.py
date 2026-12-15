"""Schedule and supervise the standalone loss evaluation through the main pool."""
import argparse
import os
import subprocess
import sys
import time

from campaign_stage7_v2 import POOL, PRIORITY, RUN, STAGE, TASK, require_node
from poollib.common import atomic, read
from poollib.monitor import progress, snapshot
from poollib.queue import submit

ROOT = STAGE / "loss"
OUT = ROOT / "results"
GROUP = "edge1210-s7-fixed-loss"


def queue(attempt):
    smoke = read(ROOT / "dsw/rank-00.json")
    assert smoke["status"] == "PASS" and smoke["paired_native_check"]
    ident = f"{GROUP}-a{attempt}"
    path = POOL.path / "tasks" / f"{ident}.json"
    if path.exists():
        task = read(path)
    else:
        task = submit(
            POOL, ["/bin/bash", str(ROOT / "entry.sh")], cwd=ROOT,
            cpus=128, memory_gb=1100, gpus=16, exclusive=True, labels={"mode": "production"},
            ident=ident, group=GROUP, priority=PRIORITY, stall_seconds=1200, timeout_seconds=7200,
            code_files=[ROOT / "measure.py", ROOT / "launch.py", STAGE / "code/environment.sh",
                        STAGE / "code/campaign_stage7_v2.py", RUN / "config.yaml", TASK / "code/joint.py",
                        ROOT / "data.json"],
            requires_status=[{"path": POOL.portable(STAGE / "records/train-complete.json"), "status": "PASS"}])
    atomic(ROOT / f"queue-a{attempt}.json", task)
    print(task["id"], task["submitted"])


def run():
    require_node()
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert len(set(devices)) == len(devices) == 16
    OUT.mkdir(exist_ok=True)
    data = read(ROOT / "data.json")
    total = data["navtest"] + data["train_probe"]
    progress(0, total, "paired-loss")
    workers = {}
    try:
        for rank, card in enumerate(devices):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=card, LOSS_RANK=str(rank))
            with (OUT / f"rank-{rank:02}.log").open("w") as log:
                workers[rank] = subprocess.Popen(
                    [sys.executable, "-B", str(ROOT / "measure.py")], env=env,
                    stdout=log, stderr=subprocess.STDOUT)
        last = 0
        while True:
            states = {rank: proc.poll() for rank, proc in workers.items()}
            for rank, code in states.items():
                if code not in (None, 0):
                    raise RuntimeError(f"rank {rank} returned {code}, check rank-{rank:02}.log")
            done = sum(read(p)["done"] for p in sorted(OUT.glob("progress-*.json")))
            if done > last:
                progress(done, total, "paired-loss")
                print(done, total, flush=True)
                last = done
            if None not in states.values():
                break
            time.sleep(10)
        assert last == total
    finally:
        for proc in workers.values():
            if proc.poll() is None:
                proc.terminate()
        for proc in workers.values():
            proc.wait(timeout=30)


def watch(attempt):
    ident = f"{GROUP}-a{attempt}"
    previous = None
    while True:
        state = snapshot(POOL, GROUP, heartbeat_seconds=180)
        task = next(t for t in state["tasks"] if t["id"] == ident)
        alerts = [a for a in state["alerts"] if a["subject"] in {ident, task.get("node")}]
        brief = dict(task=task, alerts=alerts)
        atomic(ROOT / "live.json", dict(time=state["time"], **brief))
        if brief != previous:
            print(state["time"], brief, flush=True)
            previous = brief
        if alerts:
            return 2
        if task["status"] == "COMPLETE":
            return 0
        time.sleep(35)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["queue", "run", "watch"])
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    if args.action == "run":
        run()
    elif args.action == "queue":
        queue(args.attempt)
    else:
        raise SystemExit(watch(args.attempt))
