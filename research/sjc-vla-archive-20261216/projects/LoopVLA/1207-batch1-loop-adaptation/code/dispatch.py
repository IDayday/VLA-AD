"""Advance LoopVLA training and evaluation using durable shared-queue receipts."""
import argparse
from datetime import datetime, timezone
from decimal import Decimal
import fcntl
import json
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
POOL = WORKSPACE / "compute-pool/pools/main"
CLI = WORKSPACE / "compute-pool/bin/pool"
IDENT = "loopvla-b1"
DATA = ROOT / "records/dispatch"
SEEDS = 20261121, 20261122, 20261123
GROUPS = 1, 2, 3, 4
EPOCH2_HALF = 4


def read(path):
    for attempt in range(4):
        try:
            return json.loads(path.read_text())
        except FileNotFoundError:
            return None
        except OSError:
            if attempt == 3:
                raise
            time.sleep(0.1)


def publish(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def result(task):
    return read(POOL / "results" / f"{task}.json") or read(POOL / "invalid" / f"{task}.json")


def queue(task, mode, args, priority):
    submitted_file = POOL / "tasks" / f"{task}.json"
    outcome = result(task)
    if outcome and outcome.get("status") != "COMPLETE":
        raise RuntimeError(f"{task} returned {outcome.get('status')}: {outcome}")
    if submitted_file.exists() or outcome:
        return
    codes = ["loop_model.py", "environment.sh"]
    codes += ["training.py"] if mode == "train" else ["evaluate.py", "predict.py", "score_loop.py"]
    argv = [
        str(CLI), "submit", "--id", task, "--group", IDENT, "--gpus", "16",
        "--cpus", "128", "--mem-gb", "700", "--priority", str(priority),
        "--exclusive", "--require-path", "/dev/shm/loopvla-1207-batch1",
    ]
    for file in codes:
        argv += ["--code", str(ROOT / "code" / file)]
    if mode == "train":
        argv += ["--require-status", f"{DATA / 'training-accepted.json'}=PASS"]
    else:
        argv += ["--require-status", f"{DATA / 'evaluation-accepted.json'}=PASS"]
    argv += ["--", "/bin/bash", str(ROOT / "code/run.sh"), mode, *map(str, args)]
    rec = subprocess.check_output(argv, text=True)
    publish(DATA / "submissions" / f"{task}.json", json.loads(rec))
    print("SUBMITTED", task, flush=True)


def train(group, end, resume=None):
    options = ["--resume", resume] if resume else []
    queue(
        f"{IDENT}-train-g{group}-e{end:03}", "train", [group, end, *options],
        priority=-62 if end > 2 else -61,
    )


def read_checkpoint(group, half):
    return read(ROOT / "runs" / f"g{group}" / "published" / f"half-{half:03}.json")


def evaluate(group, half, checkpoint, split, seed):
    task = f"{IDENT}-{split.lower()}-g{group}-h{half:03}-s{seed}"
    queue(task, "eval", [group, half, checkpoint, split, seed], -60 if split == "TUNE" else -59)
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


def evaluate_epoch2(group):
    receipt = read_checkpoint(group, EPOCH2_HALF)
    if receipt is None or receipt["status"] != "PASS":
        return {}
    checkpoint = receipt["checkpoint"]
    scores = {seed: evaluate(group, EPOCH2_HALF, checkpoint, "TEST", seed) for seed in SEEDS}
    entry = {
        "epoch": 2, "checkpoint": checkpoint, "NAVTEST": scores,
        "complete": all(scores.values()),
    }
    publish(DATA / f"g{group}" / "epoch-002-navtest.json", entry)
    return entry


def decision(scores):
    """Use both unrounded metrics from the same group at every stage boundary."""
    half = max(scores)
    assert half % 4 == 0 and set(scores) == set(range(1, half + 1))
    history = {}
    change = {}
    for metric in ("v1", "v2"):
        winner = max(range(1, half), key=lambda h: (scores[h][metric], -h))
        history[metric] = {"half": winner, "score": scores[winner][metric]}
        change[metric] = Decimal(str(scores[half][metric])) - Decimal(str(scores[winner][metric]))
    triggers = [k for k, delta in change.items() if delta >= Decimal("0.20")]
    return {
        "half": half, "scores": scores[half], "previous_best": history,
        "change": {k: str(v) for k, v in change.items()}, "trigger_metrics": triggers,
        "action": "continue" if triggers else "stop",
    }


def advance(group, submit_eval):
    train(group, 2)
    end = 2
    all_scores = {}
    while True:
        for half in range(2 * end - 3, 2 * end + 1):
            checkpoint = read_checkpoint(group, half)
            if checkpoint and checkpoint["status"] == "PASS" and submit_eval:
                scores = evaluate(group, half, checkpoint["checkpoint"], "TUNE", SEEDS[0])
                if scores is not None:
                    all_scores[half] = scores
        if len(all_scores) != end * 2:
            return {"end_epoch": end, "scored": sorted(all_scores)}
        test = decision(all_scores)
        publish(DATA / f"g{group}" / f"end-{end:03}.json", test)
        if test["action"] == "continue":
            checkpoint = read_checkpoint(group, 2 * end)["checkpoint"]
            end += 2
            train(group, end, checkpoint)
            continue
        best = {
            v: max(all_scores, key=lambda half: (all_scores[half][v], -half))
            for v in ("v1", "v2")
        }
        half = best["v2"]
        checkpoint = read_checkpoint(group, half)["checkpoint"]
        results = {
            seed: evaluate(group, half, checkpoint, "TEST", seed) for seed in SEEDS
        }
        entry = {
            "end_epoch": end, "scored": sorted(all_scores), "best_half": best,
            "selected_checkpoint": checkpoint, "TUNE": all_scores, "NAVTEST": results,
            "complete": all(results.values()),
        }
        publish(DATA / f"g{group}" / "selection.json", entry)
        return entry


def main():
    from accept_smoke import release_evaluation, release_training

    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    with (DATA / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            checks = {}
            for label, check in (("training_validation", release_training), ("evaluation_validation", release_evaluation)):
                try:
                    check()
                except (RuntimeError, OSError, ValueError, AssertionError) as e:
                    checks[label] = str(e)
                    print(label, str(e), flush=True)
            state = {}
            for group in GROUPS:
                try:
                    can_evaluate = (DATA / "evaluation-accepted.json").is_file()
                    row = advance(group, can_evaluate)
                    epoch2 = evaluate_epoch2(group) if can_evaluate else {}
                    row["epoch2_navtest"] = epoch2
                    row["complete"] = bool(row.get("complete") and epoch2.get("complete"))
                    state[group] = row
                except (RuntimeError, OSError, subprocess.CalledProcessError, ValueError) as e:
                    state[group] = {"error": str(e)}
                    print(group, str(e), flush=True)
            status = {"updated_utc": datetime.now(timezone.utc).isoformat(),
                      "groups": state, "validation_errors": checks}
            publish(DATA / "status.json", status)
            if args.once:
                return
            if all(row.get("complete") for row in state.values()):
                from report import finish
                try:
                    finish()
                except (RuntimeError, OSError, ValueError) as e:
                    print("report", str(e), flush=True)
                else:
                    return
            time.sleep(30)


if __name__ == "__main__":
    main()
