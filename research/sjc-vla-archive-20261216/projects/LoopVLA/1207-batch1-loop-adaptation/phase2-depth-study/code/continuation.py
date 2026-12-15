"""Register continuation tasks after the requested time and release their evaluations."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import math
from pathlib import Path
import subprocess
import time

from dispatch import CLI, DATA as PHASE2_DATA, POOL, ROOT, SEEDS, observe_task, publish, read

GROUPS = (6, 7)
IDENT = "loopvla-b1p2-continuation"
DATA = ROOT / "records/continuation"
RUNS = ROOT / "runs/continuation-006"
START_HALF = 4
END_EPOCH = 6
EPOCH_STEPS = 1317
HALVES = tuple(range(START_HALF + 1, 2 * END_EPOCH + 1))


def checkpoint_receipt(group, half, *, required=True):
    directory = (ROOT / "runs" if half == START_HALF else RUNS) / f"g{group}"
    manifest = directory / "published" / f"half-{half:03}.json"
    receipt = read(manifest)
    if receipt is None and not required:
        return None
    step = half // 2 * EPOCH_STEPS + (659 if half % 2 else 0)
    expected_files = {"model.safetensors", "optimizer.pt", "scheduler.pt", "trainer_state.json"}
    expected_files.update(f"rng_state_{rank}.pth" for rank in range(16))
    if (not receipt or receipt.get("status") != "PASS" or receipt["half"] != half
            or receipt["global_step"] != step or set(receipt["files"]) != expected_files):
        raise ValueError(f"Invalid checkpoint receipt {manifest}")
    checkpoint = directory / f"checkpoint-{step}"
    if Path(receipt["checkpoint"]).resolve() != checkpoint.resolve():
        raise ValueError(f"Unexpected checkpoint path in {manifest}")
    for filename in expected_files:
        if (checkpoint / filename).stat().st_size <= 0:
            raise ValueError(f"Empty checkpoint file {checkpoint / filename}")
    state = read(checkpoint / "trainer_state.json")
    config = read(checkpoint / "config.json")
    if (state["global_step"] != step or config["loop_group"] != group or config["loop_rounds"] != group - 2):
        raise ValueError(f"Checkpoint trainer state or loop configuration mismatch: {checkpoint}")
    return receipt


def queue(suffix, priority, script, command, files, gate):
    task = f"{IDENT}-{suffix}"
    registered = POOL / "tasks" / f"{task}.json"
    if observe_task(task):
        return task
    existing = read(registered)
    if existing is None:
        argv = [
            str(CLI), "submit", "--id", task, "--group", IDENT,
            "--gpus", "16", "--cpus", "128", "--mem-gb", "700", "--priority", str(priority),
            "--exclusive", "--require-path", "/dev/shm/loopvla-1207-batch1",
            "--code", str(ROOT.parent / "code/loop_model.py"), "--require-status", f"{gate}=PASS",
        ]
        common = ("environment.sh", "loop_depth.py")
        for file in (*common, *files):
            argv.extend(["--code", str(ROOT / "code" / file)])
        argv.extend(["--", "/bin/bash", str(ROOT / "code" / script), *map(str, command)])
        existing = json.loads(subprocess.check_output(argv, text=True))
        print("SUBMITTED", task, flush=True)
    ledger = DATA / "submissions" / f"{task}.json"
    if not ledger.is_file():
        publish(ledger, existing)
    return task


def evaluate(group, half, checkpoint, split, seed):
    task = queue(
        f"{split.lower()}-g{group}-h{half:03}-s{seed}", -65 if split == "TUNE" else -64,
        "run.sh", ["eval", group, half, checkpoint, split, seed],
        ("evaluate.py", "predict.py", "score_loop.py"), PHASE2_DATA / "evaluation-accepted.json",
    )
    path = ROOT / "evaluations" / f"g{group}" / f"half-{half:03}" / split / f"seed-{seed}" / "accepted.json"
    rec = read(path)
    if rec is None:
        if observe_task(task):
            raise RuntimeError(f"{task} exited without publishing {path}")
        return None
    expected = 17475 if split == "TUNE" else 12146
    if (any(rec[k]["coverage"] != expected or rec[k]["seed"] != seed or not math.isfinite(rec[k]["value"])
            for k in ("v1", "v2")) or rec["identity"]["checkpoint"] != checkpoint
            or rec["gpu_processes_per_card"] != 4 or rec["cpu_scorers_total"] != 32):
        raise ValueError(f"{path}: evaluation identity or coverage mismatch")
    return {k: rec[k]["value"] for k in ("v1", "v2")}


def advance(group):
    checkpoint_receipt(group, START_HALF)
    train_task = queue(
        f"train-g{group}-e{END_EPOCH:03}", -75, "resume.sh", [group],
        ("continue_train.py", "continuation.py", "dispatch.py", "training.py"), DATA / "preflight.json",
    )
    run = RUNS / f"g{group}"
    training = read(run / f"end-{END_EPOCH:03}.json")
    if observe_task(train_task) and (not training or training.get("status") != "PASS"
                                    or training.get("checkpoint_epoch") != END_EPOCH):
        raise RuntimeError(f"{train_task} exited without a valid terminal training receipt")
    tune, test = {}, {}
    for half in HALVES:
        receipt = checkpoint_receipt(group, half, required=training is not None)
        if receipt is None:
            continue
        checkpoint = receipt["checkpoint"]
        tune[half] = evaluate(group, half, checkpoint, "TUNE", SEEDS[0])
        if half == 2 * END_EPOCH:
            test = {seed: evaluate(group, half, checkpoint, "TEST", seed) for seed in SEEDS}
    complete = bool(training and len(tune) == len(HALVES) and all(tune.values())
                    and len(test) == len(SEEDS) and all(test.values()))
    return {"train_task": train_task, "training": training, "TUNE": tune, "NAVTEST": test, "complete": complete}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--submit-at", required=True, type=datetime.fromisoformat)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if args.submit_at.tzinfo is None:
        parser.error("--submit-at must include a time zone")
    DATA.mkdir(parents=True, exist_ok=True)
    with (DATA / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for group in GROUPS:
            checkpoint_receipt(group, START_HALF)
        gate = read(DATA / "preflight.json") or {}
        if (gate.get("status") != "PASS" or gate.get("submit_at_utc") != args.submit_at.isoformat()
                or gate.get("end_epoch") != END_EPOCH or gate.get("horizon_steps") != EPOCH_STEPS * END_EPOCH):
            raise RuntimeError("Continuation preflight or delayed submission time was not verified")
        while (seconds := (args.submit_at - datetime.now(timezone.utc)).total_seconds()) > 0:
            time.sleep(min(60, seconds))
        while True:
            groups = {}
            for group in GROUPS:
                try:
                    groups[group] = advance(group)
                except (OSError, RuntimeError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
                    groups[group] = {"error": str(exc)}
            status = {"updated_utc": datetime.now(timezone.utc).isoformat(), "groups": groups}
            if all(row.get("complete") for row in groups.values()):
                try:
                    from continuation_report import finish
                    finish(groups)
                except (OSError, RuntimeError, ValueError, KeyError) as exc:
                    status["report_error"] = str(exc)
            publish(DATA / "status.json", status)
            if args.once or (DATA / "completion.json").is_file():
                break
            time.sleep(30)


if __name__ == "__main__":
    main()
