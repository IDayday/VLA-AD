"""Submit one common V5 scene list to all four accepted baselines."""

import argparse
import fcntl
import json
import subprocess
import sys
from uuid import uuid4

from campaign import MODELS, SEEDS, TASK, inventories, ready, stage, write_json
from dispatch_ready import FORMAL, QUEUE, collect


ACCEPTANCE = {"1.5": "dlc-alpa15-v3", "edge": "dlc-edge-v1",
              "recog-il": "dlc-recog-il-v1", "recog-rl": "dlc-recog-rl-v1"}


def freeze(path, completed_count, count):
    covered = {model: collect(model) for model in MODELS}
    common = covered[MODELS[0]][0]
    if len(common) != completed_count * len(SEEDS) or any(
        valid != common or active for valid, active in covered.values()
    ):
        raise ValueError("The four models must have the same completed panel for this continuation")
    _, v5 = inventories()
    clips = [clip for clip, row in v5.items()
             if all((seed, clip) not in common for seed in SEEDS) and ready(row)][:count]
    if len(clips) != count:
        raise ValueError(f"Only {len(clips)} new verified V5 scenes are available; requested {count}")
    plan = {"cases": [{"clip_id": clip, "seed": seed} for clip in clips for seed in SEEDS],
            "models": {model: f"alpa1121-{model}-{uuid4().hex[:12]}" for model in MODELS}}
    write_json(path, plan)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("completed_scenes", type=int)
    parser.add_argument("--clips", type=int, default=64)
    args = parser.parse_args()
    if args.completed_scenes < 0 or args.clips < 1 or args.completed_scenes + args.clips > 875:
        parser.error("The continuation must fit inside the 875-scene V5 manifest")

    stages = TASK / "work/stages"
    snapshot = stages / f"v5-common-after{args.completed_scenes}.json"
    with (FORMAL / ".dispatch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        batch = json.loads(snapshot.read_text()) if snapshot.exists() else freeze(snapshot, args.completed_scenes, args.clips)
        if len(batch["cases"]) != args.clips * len(SEEDS):
            raise ValueError(f"The frozen scene list uses a different batch size: {snapshot}")
        for model, identifier in batch["models"].items():
            if (QUEUE / "tasks" / f"{identifier}.json").is_file():
                print(model, identifier, "already submitted", flush=True)
                continue
            output = FORMAL / identifier / "output"
            plan = output.parent / "plan.json"
            if not plan.exists():
                stage(plan, model, batch["cases"], 16, "recorded")
            acceptance = TASK / "work/acceptance" / ACCEPTANCE[model] / "acceptance.json"
            with (stages / f"{identifier}-submit.log").open("ab") as log:
                subprocess.run([sys.executable, "-B", TASK / "code/queue_batch.py", identifier, plan, output,
                                "--phase", "formal", "--accepted", acceptance], stdout=log, stderr=subprocess.STDOUT, check=True)
            print(model, identifier, len(batch["cases"]), "submitted", flush=True)


if __name__ == "__main__":
    main()
