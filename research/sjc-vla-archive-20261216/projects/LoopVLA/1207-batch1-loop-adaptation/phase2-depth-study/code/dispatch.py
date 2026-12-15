"""Schedule the fixed two-epoch depth comparison in the public compute pool."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import math
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[2]
POOL = WORKSPACE / "compute-pool/pools/main"
CLI = WORKSPACE / "compute-pool/bin/pool"
IDENT = "loopvla-b1p2"
DATA = ROOT / "records/dispatch"
SEEDS = (20261121, 20261122, 20261123)
GROUPS = (5, 6, 7)
SOURCE = WORKSPACE / "Alpamayo/1127-batch4-edge-navsim-posttraining"
START = SOURCE / "runs/g2-through-epoch-006/checkpoint-5268"


def read(path):
    for attempt in range(5):
        try:
            return json.loads(path.read_bytes())
        except FileNotFoundError:
            return None
        except OSError:
            if attempt == 4:
                raise
            time.sleep(0.15)


def publish(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def observe_task(task):
    result = read(POOL / "results" / f"{task}.json") or read(POOL / "invalid" / f"{task}.json")
    if result and result["status"] != "COMPLETE":
        raise RuntimeError(f"{task} returned {result['status']}: {result}")
    return result


def queue(suffix, mode, args, priority, gate=None):
    task = f"{IDENT}-{suffix}"
    registered = POOL / "tasks" / f"{task}.json"
    if observe_task(task) or registered.is_file():
        return task
    code = ["environment.sh", "loop_depth.py"]
    code += ["training.py"] if mode.startswith("train") else ["evaluate.py", "predict.py", "score_loop.py"]
    argv = [
        str(CLI), "submit", "--id", task, "--group", IDENT,
        "--gpus", "16", "--cpus", "128", "--mem-gb", "700", "--priority", str(priority),
        "--exclusive", "--require-path", "/dev/shm/loopvla-1207-batch1",
        "--code", str(ROOT.parent / "code/loop_model.py"),
    ]
    for file in code:
        argv += ["--code", str(ROOT / "code" / file)]
    if gate:
        argv += ["--require-status", f"{DATA / gate}=PASS"]
    argv += ["--", "/bin/bash", str(ROOT / "code/run.sh"), mode, *map(str, args)]
    submitted = subprocess.check_output(argv, text=True)
    publish(DATA / "submissions" / f"{task}.json", json.loads(submitted))
    print("SUBMITTED", task, flush=True)
    return task


def release_training():
    gate = DATA / "training-accepted.json"
    if gate.is_file():
        return
    accepted = {}
    for group in GROUPS:
        task = queue(f"smoke-g{group}", "train-smoke", [group, 2], -80)
        if not observe_task(task):
            continue
        rec = read(ROOT / "work/train-smoke" / f"g{group}" / "end-002.json")
        if not rec or rec["step"] != 2 or not math.isfinite(rec["metrics"]["train_loss"]):
            raise RuntimeError(f"Invalid 16-card training smoke for g{group}")
        accepted[group] = rec
    if len(accepted) == len(GROUPS):
        publish(gate, {"status": "PASS", "groups": accepted})
        print("ACCEPTED 16-card training", flush=True)


def release_evaluation():
    gate = DATA / "evaluation-accepted.json"
    if gate.is_file() or not (DATA / "training-accepted.json").is_file():
        return
    # The longest variant validates peak memory and inference/score concurrency.
    output = ROOT / "work/dlc-eval-smoke"
    task = queue(
        "eval-smoke", "eval",
        [7, 0, START, "TUNE", SEEDS[0], "--cases", 512, "--device-limit", 4, "--out", output], -70,
    )
    if not observe_task(task):
        return
    rec = read(output / "accepted.json")
    if not rec or rec["gpu_processes_per_card"] != 4 or rec["cpu_scorers_total"] != 32:
        raise RuntimeError("Evaluation smoke has an invalid concurrency receipt")
    if any(rec[v]["coverage"] != 512 for v in ("v1", "v2")):
        raise RuntimeError("Evaluation smoke has incomplete dual scoring")
    import numpy as np

    with np.load(ROOT / "work/dsw-eval-smoke/pred/00000.npz") as single, np.load(output / "pred/00000.npz") as multi:
        size = len(single["token"])
        np.testing.assert_array_equal(single["token"], multi["token"][:size])
        np.testing.assert_array_equal(single["plan"], multi["plan"][:size])
    publish(gate, {"status": "PASS", "receipt": str(output / "accepted.json"), "parity_samples": size})
    print("ACCEPTED 5-pass concurrent evaluation", flush=True)


def evaluate(group, half, checkpoint, split, seed):
    suffix = f"{split.lower()}-g{group}-h{half:03}-s{seed}"
    queue(
        suffix, "eval", [group, half, checkpoint, split, seed],
        -65 if split == "TUNE" else -64, gate="evaluation-accepted.json",
    )
    path = ROOT / "evaluations" / f"g{group}" / f"half-{half:03}" / split / f"seed-{seed}" / "accepted.json"
    rec = read(path)
    if rec is None:
        return None
    expected = 17475 if split == "TUNE" else 12146
    if any(rec[k]["coverage"] != expected or rec[k]["seed"] != seed for k in ("v1", "v2")):
        raise ValueError(f"{path}: incomplete evaluation")
    if Path(rec["identity"]["checkpoint"]).resolve() != Path(checkpoint).resolve():
        raise ValueError(f"{path}: evaluation checkpoint mismatch")
    return {k: rec[k]["value"] for k in ("v1", "v2")}


def advance(group):
    queue(f"train-g{group}-e002", "train", [group, 2], -75, gate="training-accepted.json")
    train_path = ROOT / "runs" / f"g{group}"
    tune = {}
    navtest = {}
    for half in (1, 2, 3, 4):
        manifest = read(train_path / "published" / f"half-{half:03}.json")
        if manifest is None:
            continue
        checkpoint = manifest["checkpoint"]
        tune[half] = evaluate(group, half, checkpoint, "TUNE", SEEDS[0])
        if half == 4:
            navtest = {seed: evaluate(group, half, checkpoint, "TEST", seed) for seed in SEEDS}
    entry = {
        "epoch": 2, "TUNE": tune, "NAVTEST": navtest,
        "complete": len(tune) == 4 and all(tune.values()) and len(navtest) == 3 and all(navtest.values()),
    }
    publish(DATA / f"g{group}.json", entry)
    return entry


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    with (DATA / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            checks = {}
            try:
                release_training()
            except (RuntimeError, OSError, ValueError, AssertionError) as error:
                checks["training_validation"] = str(error)
            rows = {}
            for group in GROUPS:
                try:
                    rows[group] = advance(group)
                except (RuntimeError, OSError, subprocess.CalledProcessError, ValueError) as error:
                    rows[group] = {"error": str(error)}
            try:
                release_evaluation()
            except (RuntimeError, OSError, ValueError, AssertionError) as error:
                checks["evaluation_validation"] = str(error)
            if all(row.get("complete") for row in rows.values()):
                try:
                    from report import finish
                    finish(rows)
                except (RuntimeError, OSError, ValueError, KeyError) as error:
                    checks["report"] = str(error)
            publish(DATA / "status.json", {
                "updated_utc": datetime.now(timezone.utc).isoformat(),
                "groups": rows, "validation_errors": checks,
            })
            if args.once or (DATA / "completion.json").is_file():
                return
            time.sleep(30)


if __name__ == "__main__":
    main()
