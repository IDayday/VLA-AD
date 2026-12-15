"""Launch one Waymo worker per allocated physical PPU, with durable frame checkpoints."""

import os
import socket
import subprocess
import sys
from time import sleep

import torch

from common import FREEZE, HERE, JOB, OUT, TASK, once, read, sha

sys.path.insert(0, str(TASK.parents[1] / "compute-pool"))
from poollib.monitor import progress


def launch():
    target = OUT / "dlc"
    target.mkdir(parents=True, exist_ok=True)
    design = read(FREEZE)
    if (socket.gethostname() != f"{JOB}-master-0" or
            read(OUT / "dsw/accepted.json")["freeze_sha256"] != sha(FREEZE)):
        raise ValueError("Need the authorized DLC job and accepted DSW native-scoring smoke")
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if len(set(devices)) != 16 or torch.cuda.device_count() != 16:
        raise ValueError("The formal run must hold exactly 16 physical cards")
    num_frames = len(design["targets"])
    workers = []
    try:
        for rank, device in enumerate(devices):
            argv = [sys.executable, "-Bu", str(HERE / "inference.py"), "worker", "--profile", "dlc",
                    "--rank", str(rank), "--world", "16"]
            with (target / f"rank-{rank:02d}.log").open("a") as log:
                workers.append(subprocess.Popen(argv, env={**os.environ, "CUDA_VISIBLE_DEVICES": device},
                                                stdout=log, stderr=subprocess.STDOUT))
        while True:
            codes = [process.poll() for process in workers]
            done = sum(1 for _ in (target / "frames").glob("*.json"))
            progress(done, num_frames, "WOD E2E paired frame predictions")
            if any(code not in (0, None) for code in codes):
                raise RuntimeError(f"Waymo worker failed, see rank logs in {target}: {codes}")
            if all(code == 0 for code in codes):
                break
            sleep(5)
    finally:
        for process in workers:
            if process.poll() is None:
                process.terminate()
        for process in workers:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    receipts = [read(target / f"rank-{rank:02d}.json") for rank in range(16)]
    if (len({row["worker"]["uuid"] for row in receipts}) != 16 or
            sorted(key for row in receipts for key in row["frames"]) != design["targets"]):
        raise ValueError("Physical devices and frame coverage differ from the frozen roster")
    once(target / "predictions-complete.json",
         {"task": os.getenv("COMPUTE_POOL_TASK"), "node": socket.gethostname(), "frames": num_frames,
          "freeze_sha256": sha(FREEZE), "rank_receipts": [sha(target / f"rank-{r:02d}.json") for r in range(16)]})


if __name__ == "__main__":
    launch()
