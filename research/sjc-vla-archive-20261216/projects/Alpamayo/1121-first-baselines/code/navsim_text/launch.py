"""Run one 16-PPU NAVSIM text replay shard under the compute pool."""

import errno
from contextlib import ExitStack
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
from time import sleep

from text_paths import PROJECT, WORK, read, retry, write


CODE = Path(__file__).parent
DRIVER = PROJECT / "public/envs/alpamayo-drivers-ppu22/bin/python"
IO_ERRORS = {errno.ESTALE, errno.EIO, errno.EAGAIN, errno.ETIMEDOUT}


def launch(path, output):
    plan = read(path)
    node = f"{plan['job_id']}-master-0"
    if (socket.gethostname(), os.environ["COMPUTE_POOL_NODE"], os.environ["COMPUTE_POOL_TASK"]) != (
            node, node, plan["id"]):
        raise ValueError("Unexpected task or physical node")
    ranks = plan["ranks"]
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if ranks != 16 or "" in devices or len(devices) != ranks or len(set(devices)) != ranks:
        raise ValueError("Expected 16 distinct PPU slots")
    cpu_ids = sorted(os.sched_getaffinity(0))
    if len(cpu_ids) < ranks:
        raise ValueError("CPU placement cannot cover the worker processes")
    sys.path.insert(0, str(PROJECT.parent / "compute-pool"))
    from poollib.monitor import progress

    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PYTHONPATH=str(PROJECT / "public/tools/alpamayo2-edge/src"))
    running, roots = [], []
    counts = [0] * ranks
    try:
        with ExitStack() as logs:
            for rank, device in enumerate(devices):
                folder = output / f"rank-{rank:02}"
                cache = folder / "cache"
                retry(lambda: cache.mkdir(parents=True, exist_ok=True))
                log = logs.enter_context(retry(lambda: (folder / "predict.log").open("a")))
                rank_env = dict(env, CUDA_VISIBLE_DEVICES=device, TMPDIR=str(cache),
                                XDG_CACHE_HOME=str(cache), ALPASIM_NATIVE_CACHE_DIR=str(cache))
                affinity = ",".join(map(str, cpu_ids[rank::ranks]))
                running.append(subprocess.Popen(["taskset", "-c", affinity, DRIVER, "-B",
                                                 CODE / "replay.py", path, folder / "predictions", "--rank", str(rank)],
                                                env=rank_env, stdout=log, stderr=subprocess.STDOUT))
                roots.append(folder / "predictions")
            while True:
                for index, root in enumerate(roots):
                    try:
                        counts[index] = max(counts[index], read(root / "LIVE.json")["scenes"])
                    except FileNotFoundError:
                        continue
                    except OSError as error:
                        if error.errno not in IO_ERRORS:
                            raise
                try:
                    progress(sum(counts), len(plan["cases"]), "replay")
                except OSError as error:
                    if error.errno not in IO_ERRORS:
                        raise
                if all(child.poll() is not None for child in running):
                    break
                sleep(12)
            failures = {rank: p.returncode for rank, p in enumerate(running) if p.returncode != 0}
            if failures:
                raise RuntimeError(f"Replay ranks failed: {failures}")
    finally:
        for child in running:
            if child.poll() is None:
                child.terminate()
        for child in running:
            child.wait()

    receipts = [read(root / "ACCEPTED.json") for root in roots]
    uuids = sorted({receipt["uuid"] for receipt in receipts})
    scenes, exact, with_text = (sum(r[key] for r in receipts) for key in ("scenes", "exact", "with_text"))
    if len(uuids) != ranks or scenes != len(plan["cases"]):
        raise ValueError("Incomplete physical or scientific coverage")
    if plan["kind"] == "gate" and (exact, with_text) != (scenes, scenes):
        raise ValueError(f"Gate failed: {scenes=} {exact=} {with_text=}")
    write(output / "ACCEPTED.json", {"status": "accepted", "id": plan["id"], "node": plan["job_id"],
                                     "scenes": scenes, "exact": exact, "with_text": with_text, "uuids": uuids})


def stop(*_):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, stop)
    plan, output = [Path(value).resolve() for value in sys.argv[1:]]
    if not plan.is_relative_to(WORK) or not output.is_relative_to(WORK):
        raise ValueError("Use task-local plans and output")
    launch(plan, output)
