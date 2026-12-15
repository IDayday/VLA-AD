"""Run the selected deep checkpoints on NAVTEST before releasing the shallow continuations."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import math
from pathlib import Path
import subprocess
import time

from continuation import checkpoint_receipt as deep_checkpoint, EPOCH_STEPS
from dispatch import CLI, DATA as PHASE2_DATA, POOL, ROOT, SEEDS, observe_task, publish, read

DATA = ROOT / "records/depth-followup"
RUNS = ROOT / "runs/continuation-004"
END_EPOCH = 4
START_HALF = 4
END_HALF = 2 * END_EPOCH
GROUPS = (3, 5)
SELECTED_GROUPS = (6, 7)
IDENT = "loopvla-b1p2-depth-followup"
REPORT = ROOT.parents[1] / "doc/work-output" / ROOT.parent.name
EVAL_SOURCES = ("evaluate.py", "predict.py", "score_loop.py")
TRAIN_SOURCES = ("depth_followup.py", "depth_followup_train.py", "training.py", "continuation.py", "dispatch.py")


def start_run(group):
    return (ROOT.parent if group == 3 else ROOT) / "runs" / f"g{group}"


def shallow_checkpoint(group, half, required=True):
    directory = start_run(group) if half == START_HALF else RUNS / f"g{group}"
    path = directory / "published" / f"half-{half:03}.json"
    receipt = read(path)
    if receipt is None and not required:
        return None
    step = half // 2 * EPOCH_STEPS + (659 if half % 2 else 0)
    checkpoint = directory / f"checkpoint-{step}"
    files = {"model.safetensors", "optimizer.pt", "scheduler.pt", "trainer_state.json", "config.json"}
    files.update(f"rng_state_{rank}.pth" for rank in range(16))
    if (not receipt or receipt.get("status") != "PASS" or receipt["half"] != half
            or receipt["global_step"] != step or Path(receipt["checkpoint"]) != checkpoint
            or any((checkpoint / filename).stat().st_size <= 0 for filename in files)):
        raise ValueError(f"Invalid checkpoint at {path}")
    state = read(checkpoint / "trainer_state.json")
    config = read(checkpoint / "config.json")
    if state["global_step"] != step or config["loop_group"] != group:
        raise ValueError(f"Checkpoint identity mismatch at {checkpoint}")
    if config.get("loop_rounds", 2) != {3: 2, 5: 3}[group]:
        raise ValueError(f"Checkpoint depth mismatch at {checkpoint}")
    return receipt


def queue(suffix, priority, script, args, files, gate):
    task = f"{IDENT}-{suffix}"
    result = observe_task(task)
    existing = read(POOL / "tasks" / f"{task}.json")
    if existing is None and result is None:
        argv = [str(CLI), "submit", "--id", task, "--group", IDENT,
                "--gpus", "16", "--cpus", "128", "--mem-gb", "700", "--exclusive",
                "--priority", str(priority), "--require-path", "/dev/shm/loopvla-1207-batch1",
                "--require-status", f"{gate}=PASS", "--code", str(ROOT.parent / "code/loop_model.py")]
        for file in ("environment.sh", "loop_depth.py", *files):
            argv.extend(["--code", str(ROOT / "code" / file)])
        argv.extend(["--", "/bin/bash", str(ROOT / "code" / script), *map(str, args)])
        existing = json.loads(subprocess.check_output(argv, text=True))
        print("SUBMITTED", task, flush=True)
    ledger = DATA / "submissions" / f"{task}.json"
    if existing and not ledger.exists():
        publish(ledger, existing)
    return task


def evaluation(group, half, checkpoint, split, seed):
    path = ROOT / "evaluations" / f"g{group}" / f"half-{half:03}" / split / f"seed-{seed}" / "accepted.json"
    task = queue(f"{split.lower()}-g{group}-h{half:03}-s{seed}", -65 if split == "TUNE" else -64,
                 "run.sh", ["eval", group, half, checkpoint, split, seed], EVAL_SOURCES,
                 PHASE2_DATA / "evaluation-accepted.json")
    result = observe_task(task)
    if result is None:
        return None
    rec = read(path)
    expected = 17475 if split == "TUNE" else 12146
    if (not rec or rec["identity"]["checkpoint"] != checkpoint or rec["identity"]["split"] != split
            or rec["identity"]["epoch"] != half / 2 or rec["gpu_processes_per_card"] != 4 or rec["cpu_scorers_total"] != 32
            or any(rec[v]["coverage"] != expected or rec[v]["seed"] != seed or not math.isfinite(rec[v]["value"])
                   for v in ("v1", "v2"))):
        raise ValueError(f"Invalid evaluation receipt at {path}")
    return {v: rec[v]["value"] for v in ("v1", "v2")}


def selected_group(group):
    original = read(REPORT / "depth-continuation.json")[str(group - 2)]
    if set(original["best_TUNE_half"].values()) != {END_HALF}:
        raise ValueError(f"G{group} did not select the epoch {END_EPOCH} checkpoint on both TUNE metrics")
    checkpoint = deep_checkpoint(group, END_HALF)["checkpoint"]
    navtest = {seed: evaluation(group, END_HALF, checkpoint, "TEST", seed) for seed in SEEDS}
    return {"checkpoint": checkpoint, "TUNE": original["all_TUNE"][str(END_HALF)],
            "NAVTEST": navtest, "complete": all(navtest.values())}


def continued_group(group):
    source = shallow_checkpoint(group, START_HALF)
    task = queue(f"train-g{group}-e{END_EPOCH:03}", -75, "depth_followup_resume.sh", [group], TRAIN_SOURCES,
                 DATA / "training-release.json")
    run = RUNS / f"g{group}"
    result = observe_task(task)
    training = read(run / f"end-{END_EPOCH:03}.json") if result else None
    if result and (not training or training["status"] != "PASS" or training["step"] != END_EPOCH * EPOCH_STEPS):
        raise ValueError(f"Missing terminal training receipt at {run}")
    tune, navtest = {}, {}
    for half in range(START_HALF + 1, END_HALF + 1):
        receipt = shallow_checkpoint(group, half, required=training is not None)
        if receipt is None:
            continue
        checkpoint = receipt["checkpoint"]
        tune[half] = evaluation(group, half, checkpoint, "TUNE", SEEDS[0])
        if half == END_HALF:
            navtest = {seed: evaluation(group, half, checkpoint, "TEST", seed) for seed in SEEDS}
    return {"start": source["checkpoint"], "training": training, "TUNE": tune, "NAVTEST": navtest,
            "complete": bool(training and len(tune) == 4 and all(tune.values()) and navtest and all(navtest.values()))}


def collect(groups, action):
    rows = {}
    for group in groups:
        try:
            rows[group] = action(group)
        except (OSError, RuntimeError, ValueError, KeyError, subprocess.CalledProcessError) as error:
            rows[group] = {"error": repr(error)}
    return rows


def complete(rows):
    return bool(rows) and all(row.get("complete") for row in rows.values())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true")
    options = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    with (DATA / "controller.lock").open("a") as controller:
        fcntl.flock(controller, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            chosen = collect(SELECTED_GROUPS, selected_group)
            resumed = {}
            status = {"updated_utc": datetime.now(timezone.utc).isoformat(), "selected": chosen, "resumed": resumed}
            if complete(chosen):
                try:
                    from depth_followup_report import write_selected, finish
                    write_selected(chosen)
                    preflight = read(DATA / "training-preflight.json")
                    if not preflight or preflight.get("status") != "PASS":
                        raise ValueError("Shallow continuation preflight receipt is pending")
                    if not (DATA / "training-release.json").is_file():
                        publish(DATA / "training-release.json", {"status": "PASS", "selected": chosen})
                        print("ACCEPTED six epoch-four NAVTEST runs", flush=True)
                    resumed.update(collect(GROUPS, continued_group))
                    if complete(resumed):
                        finish(chosen, resumed)
                except (OSError, RuntimeError, ValueError, KeyError) as error:
                    status["error"] = repr(error)
            publish(DATA / "status.json", status)
            if options.once or (DATA / "completion.json").is_file():
                return
            time.sleep(30)


if __name__ == "__main__":
    main()
