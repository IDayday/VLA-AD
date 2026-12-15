"""Run the main-seed 875-scene AlpaSim benchmark for an epoch-4 checkpoint."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from benchmark_inputs import EPOCH, RECORDS, ROOT, SEEDS, VARIANTS, require_worker, weights
from stage2_job import NODES, read, stamp, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("seed", type=int, choices=SEEDS[:1])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path, help="Dedicated output path for a comparison run")
    args = parser.parse_args()
    host = require_worker(args.smoke)
    checkpoint = weights(args.variant)
    reference = Path(os.environ["BATCH4"]) / "selection/alpasim/plans/g2/seed-20261122/plan.json"
    plan = read(reference)
    cases = plan["cases"]
    clips = [row["clip_id"] for row in cases]
    if len(clips) != 875 or len(set(clips)) != 875 or set(clips) != set(plan["scenes"]) or plan["navigation"] != "recorded":
        raise RuntimeError("The original 875-scene AlpaSim manifest changed")
    if args.smoke:
        cases = cases[:1]
        chosen = cases[0]["clip_id"]
        plan["scenes"] = {chosen: plan["scenes"][chosen]}
        plan["hoods"] = {chosen: plan["hoods"][chosen]}
        plan["smoke_steps"] = 36
    plan.update(group=args.variant, epoch=EPOCH, checkpoint=str(checkpoint), seed=args.seed,
                partition="smoke" if args.smoke else "eval875", ranks=1 if args.smoke else 16,
                eligible_jobs=sorted(NODES), cases=[dict(row, seed=args.seed) for row in cases])
    prefix = "dsw-alpasim" if args.smoke else "alpasim"
    if args.output:
        output = args.output.resolve()
    else:
        output = ROOT / "runs" / prefix / args.variant / str(args.seed)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "plan.json"
    write(path, plan)
    os.environ["SFT_BENCHMARK_VARIANT"] = args.variant
    host_python = Path(os.environ["UV_PROJECT_ENVIRONMENT"]) / "bin/python"
    runner = ROOT / "code/alpasim_batch.py"
    rollout = output / "rollouts"
    exit_status = rollout / "exit-status.json"
    if rollout.exists() and (not exit_status.is_file() or any(read(exit_status).values())):
        rollout.rename(rollout.with_name(f"rollouts-incomplete-{time.time_ns()}"))
    command = [host_python, "-B", runner, path, rollout]
    if not exit_status.is_file():
        subprocess.run(list(map(str, command)), check=True)
    subprocess.run(list(map(str, (*command, "--verify"))), check=True)
    result = read(output / "accepted.json")
    if (result["status"], result["coverage"], result["seed"], result["checkpoint"]) != (
            "accepted", len(cases), args.seed, str(checkpoint)):
        raise RuntimeError("Incomplete AlpaSim acceptance")
    row = dict(**result, accepted_at=stamp(), variant=args.variant, node=host, output=str(output))
    row["status"] = "PASS"
    receipt = output / "run-acceptance.json" if args.output else RECORDS / f"{prefix}-{args.variant}-{args.seed}.json"
    write(receipt, row)
    print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
