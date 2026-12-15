"""Select each shallow model on full TUNE and prioritize its three NAVTEST runs."""
import argparse
from datetime import datetime, timezone
import fcntl
import math
from pathlib import Path
import time

from depth_followup import (DATA, END_HALF, EVAL_SOURCES, GROUPS, IDENT, ROOT, SEEDS, START_HALF,
                            collect, complete, evaluation, queue, shallow_checkpoint, start_run)
from dispatch import DATA as PHASE2_DATA, observe_task, publish, read


def tune_rows(group):
    location = start_run(group).parents[1]
    rows = {}
    for half in range(1, END_HALF + 1):
        if half > START_HALF and observe_task(f"{IDENT}-tune-g{group}-h{half:03}-s{SEEDS[0]}") is None:
            continue
        original = half <= START_HALF
        root = location if original else ROOT
        receipt = (read(start_run(group) / "published" / f"half-{half:03}.json") if original
                   else shallow_checkpoint(group, half))
        path = root / "evaluations" / f"g{group}" / f"half-{half:03}" / "TUNE" / f"seed-{SEEDS[0]}" / "accepted.json"
        rec = read(path)
        if (not receipt or not rec or rec["identity"]["checkpoint"] != receipt["checkpoint"]
                or rec["identity"]["group"] != group or rec["identity"]["epoch"] != half / 2
                or any(rec[v]["coverage"] != 17475 or rec[v]["seed"] != SEEDS[0]
                       or not math.isfinite(rec[v]["value"]) for v in ("v1", "v2"))):
            raise ValueError(f"Invalid TUNE receipt at {path}")
        rows[half] = {"checkpoint": receipt["checkpoint"], **{v:rec[v]["value"] for v in ("v1", "v2")}}
    return rows


def navtest(group, half, checkpoint, seed):
    if half <= START_HALF:
        root = start_run(group).parents[1]
        path = root / "evaluations" / f"g{group}" / f"half-{half:03}" / "TEST" / f"seed-{seed}" / "accepted.json"
        rec = read(path)
        if (rec and rec["identity"]["checkpoint"] == checkpoint
                and all(rec[v]["coverage"] == 12146 and rec[v]["seed"] == seed
                        and math.isfinite(rec[v]["value"]) for v in ("v1", "v2"))):
            return {v:rec[v]["value"] for v in ("v1", "v2")}
    priority = -66
    queue(f"test-g{group}-h{half:03}-s{seed}", priority, "run.sh",
          ["eval", group, half, checkpoint, "TEST", seed], EVAL_SOURCES, PHASE2_DATA / "evaluation-accepted.json")
    return evaluation(group, half, checkpoint, "TEST", seed)


def select(group):
    history = tune_rows(group)
    if len(history) != END_HALF:
        return {"scored_halves": sorted(history), "complete": False}
    best = {v:max(history, key=lambda half:(history[half][v], -half)) for v in ("v1", "v2")}
    half = best["v2"]
    checkpoint = history[half]["checkpoint"]
    results = {seed:navtest(group, half, checkpoint, seed) for seed in SEEDS}
    return {"best_half": best, "checkpoint": checkpoint, "TUNE": history, "NAVTEST": results,
            "complete": all(results.values())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    with (DATA / "tune-selection.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            rows = collect(GROUPS, select)
            data = {"time_utc": datetime.now(timezone.utc).isoformat(), "groups": rows}
            publish(DATA / "tune-selection.json", data)
            if complete(rows):
                publish(DATA / "selection-completion.json", {"status": "PASS", **data})
                return
            if args.once:
                return
            time.sleep(10)


if __name__ == "__main__":
    main()
