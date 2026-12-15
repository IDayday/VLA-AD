"""Run the accepted TRACE NavSafe protocol with the project's primary seed."""
import argparse
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from poollib.common import atomic, read
from poollib.monitor import progress

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[4]
TRACE = WORKSPACE / "TRACE/1210-batch1-pufferdrive_teacher"
HISTORY = TRACE / "output/navsafe-edge/dlc-full280"
POOL = WORKSPACE / "compute-pool/pools/main"
TASK_ID = "edge1210-original-edge-navsafe-s20261122"
MARKER = Path("/dev/shm/edge1210-s7-e07-s20261122-navsafe-allowed")
ALLOWED = frozenset(("dlc1kgae4r1bi2iq", "dlc1tbxednwlxv82", "dlcvy04jvbvkwf4k", "dlcw7ybd7pcjmbu1"))
DATA = Path("/mnt/data/NavSafe/full_test")
WEIGHTS = Path("/mnt/LLM_weight/nvidia/Alpamayo2-Edge")
MODEL = "alpamayo2_edge"
SEED = 20261122
SMOKE_SCENE = "03b66343e1ac5d68"


def verify_worker():
    host = socket.gethostname()
    owner = read(Path(os.environ["COMPUTE_POOL_RUN_DIR"]) / "OWNER.json")
    binding = read(POOL / "bindings" / f"{host}.json")
    job = owner["instance_id"]
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert job in ALLOWED and host == owner["node"] == f"{job}-master-0"
    assert binding["status"] == "BOUND" and binding["instance_id"] == job
    assert MARKER.read_text().strip() == host and os.environ["COMPUTE_POOL_TASK"] == TASK_ID
    assert len(owner["allocation"]["devices"]) == len(devices) == len(set(devices)) == 16 and all(devices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    old_plan = read(HISTORY / "PLAN.json")
    old_result = read(HISTORY / "ACCEPTANCE.json")
    assert (old_result["status"], old_result["model"], old_result["checkpoint"], old_result["seed"]) == (
        "SCORED", MODEL, str(WEIGHTS), 0)
    assert old_plan["commit"] == old_result["commit"] and old_plan["frames"] == 1200
    assert set(old_plan["scenes"]) == {p.name for p in DATA.iterdir() if p.is_dir()}
    assert len(old_plan["scenes"]) == 280

    out = ROOT / ("dsw" if args.smoke else "formal")
    rollout_env = dict(os.environ)
    if args.smoke:
        rollout_env["CUDA_VISIBLE_DEVICES"] = "0"
    else:
        verify_worker()
    # This wrapper checks the bound worker and publishes progress. The legacy evaluator
    # used COMPUTE_POOL_NODE only for progress and its original single-node restriction.
    rollout_env.pop("COMPUTE_POOL_NODE", None)
    argv = [sys.executable, "-B", str(TRACE / "code/navsafe_eval.py"), str(out),
            "--model", MODEL, "--seed", str(SEED), "--port-base", "31840"]
    if args.smoke:
        argv.extend(("--token", SMOKE_SCENE))
    count = 1 if args.smoke else len(old_plan["scenes"])
    with subprocess.Popen(argv, env=rollout_env, cwd=TRACE) as rollout:
        while rollout.poll() is None:
            if not args.smoke:
                progress(len(list((out / "receipts").glob("*.json"))), count, "navsafe_episodes")
            time.sleep(8)
        if rollout.returncode:
            raise RuntimeError(f"TRACE NavSafe rollouts exited with {rollout.returncode}, see {out}")
    if not args.smoke:
        progress(count, count, "navsafe_episodes")

    argv = ["/bin/bash", str(TRACE / "code/navsafe_score.sh"), str(out)]
    if not args.smoke:
        argv.append("--full")
    subprocess.run(argv, cwd=TRACE, check=True)
    result = read(out / "ACCEPTANCE.json")
    assert (result["status"], result["seed"], result["model"], result["checkpoint"], result["commit"]) == (
        "SCORED", SEED, MODEL, str(WEIGHTS), old_plan["commit"])
    assert result["planned"] == result["overall"]["cells"] == count
    assert result["overall"]["scored"] + result["overall"]["excluded"] == count
    assert result["overall"]["scored"] > 0
    atomic(ROOT / "records" / ("smoke.json" if args.smoke else "accepted.json"),
           dict(result, source=str(out / "ACCEPTANCE.json"), node=socket.gethostname()))
    print(f"NavSafe seed {SEED} scored {result['overall']['scored']}/{count}", flush=True)


if __name__ == "__main__":
    main()
