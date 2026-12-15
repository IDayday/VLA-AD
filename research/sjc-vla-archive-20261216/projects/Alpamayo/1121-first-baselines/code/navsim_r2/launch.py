"""Run one public-pool NAVSIM inference or CPU scoring shard."""

import argparse
from contextlib import ExitStack
import hashlib
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
from time import sleep

from contract import PROJECT, TRANSIENT_IO, WORK, read, retry, write


CODE = Path(__file__).parent
DRIVER = PROJECT / "public/envs/alpamayo-drivers-ppu22/bin/python"


def launch(plan_path, root, mode, version=None):
    plan = read(plan_path)
    ranks = plan["ranks"]
    all_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if mode == "infer" and (len(all_devices) != ranks or len(set(all_devices)) != ranks or "" in all_devices):
        raise ValueError(f"Inference requires {ranks} unique PPUs")
    cpu_ids = sorted(os.sched_getaffinity(0))
    if len(cpu_ids) < ranks:
        raise ValueError(f"Need CPU placement for {ranks} independent processes")
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1")
    model = plan["model"]
    if mode == "infer":
        tool = "alpamayo1-5" if model == "1.5" else "alpamayo2-edge"
        env["PYTHONPATH"] = str(PROJECT / f"public/tools/{tool}/src")
    running, outputs = [], []
    phase = "navsim_trajectory" if mode == "infer" else f"navsim_score_v{version}"
    sys.path.insert(0, str(PROJECT.parent / "compute-pool"))
    from poollib.monitor import progress

    try:
        with ExitStack() as stack:
            for rank in range(ranks):
                folder = root / f"rank-{rank:02}"
                folder.mkdir(parents=True, exist_ok=True)
                cache = folder / f"cache-{phase}"
                cache.mkdir(exist_ok=True)
                rank_env = dict(env, XDG_CACHE_HOME=str(cache), NUMBA_CACHE_DIR=str(cache / "numba"),
                                MPLCONFIGDIR=str(cache / "matplotlib"), TMPDIR=str(cache),
                                ALPASIM_NATIVE_CACHE_DIR=str(cache))
                if mode == "infer":
                    command = [DRIVER, "-B", CODE / "infer.py", plan_path, folder / "predictions"]
                    if model == "1.5":
                        command.insert(0, PROJECT / "bin/with-team-weights-readonly")
                    outputs.append(folder / "predictions")
                    rank_env["CUDA_VISIBLE_DEVICES"] = all_devices[rank]
                else:
                    output = folder / f"score-v{version}"
                    outputs.append(output)
                    command = [sys.executable, "-B", CODE / "score.py", str(version), plan_path, folder / "predictions", output]
                affinity = ",".join(map(str, cpu_ids[rank::ranks]))
                log = stack.enter_context(retry(lambda: (folder / f"{phase}.log").open("a")))
                running.append(subprocess.Popen(["taskset", "-c", affinity, *command, "--rank", str(rank)],
                                                env=rank_env, stdout=log, stderr=subprocess.STDOUT))
            counts = [0] * ranks
            while True:
                for rank, output in enumerate(outputs):
                    try:
                        counts[rank] = max(counts[rank], read(output / "LIVE.json")["scenes"])
                    except FileNotFoundError:
                        continue
                    except OSError as error:
                        if error.errno not in TRANSIENT_IO:
                            raise
                        print(f"Rank {rank} progress unavailable: {error}", flush=True)
                try:
                    progress(sum(counts), len(plan["cases"]), phase)
                except OSError as error:
                    if error.errno not in TRANSIENT_IO:
                        raise
                    print(f"Pool progress temporarily unavailable: {error}", flush=True)
                if all(child.poll() is not None for child in running):
                    break
                sleep(12)
            if any(child.returncode != 0 for child in running):
                raise RuntimeError(f"{phase} failed in one or more ranks; check rank logs")
    finally:
        for child in running:
            if child.poll() is None:
                child.terminate()
        for child in running:
            child.wait()

    receipt = "INFERRED.json" if mode == "infer" else "SCORED.json"
    rows = [read(p / receipt) for p in outputs]
    scenes = sum(row["scenes"] for row in rows)
    if scenes != len(plan["cases"]):
        raise ValueError("Accepted shard coverage differs from the plan")
    result = {"status": rows[0]["status"], "model": model, "scenes": scenes, "rank_count": ranks}
    if mode == "infer":
        devices = sorted({row["device"] for row in rows})
        if len(devices) != ranks:
            raise ValueError("Inference ranks reused a physical PPU")
        result["devices"] = devices
    else:
        result["version"] = version
    write(root / (receipt if mode == "infer" else f"SCORED-v{version}.json"), result)


def stop(signum, frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("infer", "score", "gate"))
    parser.add_argument("plan", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--task-id")
    args = parser.parse_args()
    plan, root = args.plan.resolve(strict=True), args.root.resolve()
    if not plan.is_relative_to(WORK) or not root.is_relative_to(WORK):
        parser.error("Plan and outputs must belong to this task")
    signal.signal(signal.SIGTERM, stop)
    plan_hash = hashlib.sha256(retry(plan.read_bytes)).hexdigest()
    execution = {"task": os.environ["COMPUTE_POOL_TASK"], "node": os.environ["COMPUTE_POOL_NODE"],
                 "plan_sha256": plan_hash}
    staged = read(plan)
    expected_id = staged["id"] + ("-score" if args.mode == "score" else "")
    if args.task_id:
        if not args.task_id.startswith(expected_id + "-r"):
            raise ValueError("Recovery task must retain its original shard identity")
        expected_id = args.task_id
    if execution["task"] != expected_id or execution["node"] != socket.gethostname():
        raise ValueError("Unexpected compute-pool identity")
    if args.mode in ("infer", "gate"):
        write(root / "execution.json", execution)
        launch(plan, root, "infer")
    if args.mode in ("score", "gate"):
        if read(root / "execution.json")["plan_sha256"] != plan_hash:
            raise ValueError("Inference used a different frozen plan")
        versions = [2] if staged["split"] == "NAVHARD" else [1, 2]
        for version in versions:
            launch(plan, root, "score", version)
        write(root / "ACCEPTED.json", {**execution, "status": "accepted",
                                      "model": staged["model"], "scenes": len(staged["cases"]),
                                      "ranks": staged["ranks"], "versions": versions})


if __name__ == "__main__":
    main()
