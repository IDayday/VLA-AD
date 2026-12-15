"""Submit new ready cases and resume only missing cases from terminal batches."""

import argparse
import fcntl
import json
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

from aggregate_campaign import read_receipts
from campaign import MODELS, PROJECT, SEEDS, TASK, inventories, ready, stage


FORMAL = TASK / "work/formal"
QUEUE = PROJECT.parent / "compute-pool/pools/main"


def collect(model):
    batches = list(FORMAL.glob(f"alpa1121-{model}-*/output"))
    valid = read_receipts(batches)
    completed = {(seed, clip) for (name, seed, clip) in valid if name == model}
    active = set()
    for plan_file in FORMAL.glob(f"alpa1121-{model}-*/plan.json"):
        task_id = plan_file.parent.name
        registered = (QUEUE / "tasks" / f"{task_id}.json").exists()
        terminal = any((QUEUE / status_dir / f"{task_id}.json").exists() for status_dir in ("results", "invalid"))
        if registered and not terminal:
            plan = json.loads(plan_file.read_text())
            active.update((item["seed"], item["clip_id"]) for item in plan["cases"])
    return completed, active


def next_batch(model, phase, count):
    completed, active = collect(model)
    full, filtered = inventories()
    candidates = filtered if phase == "recorded" else {clip: row for clip, row in full.items() if clip not in filtered}
    missing = {}
    for clip, row in candidates.items():
        seeds = [seed for seed in SEEDS if (seed, clip) not in completed | active]
        if seeds:
            missing[clip] = seeds
    chosen = [clip for clip in missing if ready(candidates[clip])][:count]
    return [{"clip_id": clip, "seed": seed} for clip in chosen for seed in missing[clip]], len(completed), len(active)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--navigation", choices=("recorded", "geometry"), default="recorded")
    parser.add_argument("--clips-per-batch", type=int, default=32)
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--acceptance", type=Path, help="Real 16-device model acceptance receipt")
    parser.add_argument("--cpus", type=int, default=128)
    parser.add_argument("--mem-gb", type=int, default=512)
    parser.add_argument("--edge-empty-geometry-nav", action="store_true")
    args = parser.parse_args()
    if args.clips_per_batch < 1 or (args.submit and args.acceptance is None):
        parser.error("Supply a positive batch size and model acceptance before submission")
    FORMAL.mkdir(exist_ok=True)
    with (FORMAL / ".dispatch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cases, completed, active = next_batch(args.model, args.navigation, args.clips_per_batch)
        print(json.dumps({"model": args.model, "navigation": args.navigation, "complete": completed,
                          "in_flight": active, "in_next_batch": len(cases)}), flush=True)
        if not args.submit or not cases:
            return
        task_id = f"alpa1121-{args.model}-{uuid4().hex[:12]}"
        directory = FORMAL / task_id
        plan = directory / "plan.json"
        stage(plan, args.model, cases, 16, args.navigation, edge_empty_geometry_nav=args.edge_empty_geometry_nav)
        subprocess.run([sys.executable, "-B", TASK / "code/queue_batch.py", task_id, plan, directory / "output",
                        "--phase", "formal", "--accepted", args.acceptance,
                        "--cpus", str(args.cpus), "--mem-gb", str(args.mem_gb)], check=True)


if __name__ == "__main__":
    main()
