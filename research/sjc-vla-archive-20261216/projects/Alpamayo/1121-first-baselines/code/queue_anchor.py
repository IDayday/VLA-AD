"""Submit immutable action-anchor shards from the accepted three-seed baseline inventory."""

import argparse
import json
from pathlib import Path
import subprocess

from anchor_batch import WORK
from campaign import PROJECT, TASK, SEEDS, inventories, write_json


def submit(name, phase, cases, jobs, gate):
    model = cases[0]["model"]
    plan = {"model": model, "ranks": 16, "step_limit": 0, "eligible_jobs": sorted(jobs), "cases": cases}
    plans = WORK / "plans"
    plans.mkdir(exist_ok=True)
    path = plans / f"{name}.json"
    if path.exists():
        if json.loads(path.read_text()) != plan:
            raise ValueError(f"Existing shard differs from the requested plan: {path}")
    else:
        write_json(path, plan)
    pool = PROJECT.parent / "compute-pool"
    queued = pool / "pools/main/tasks" / f"{name}.json"
    if queued.is_file():
        return
    stage = json.loads(gate.read_text())
    if stage.get("status") != "accepted" or stage["model"] != model:
        raise ValueError(f"Missing model-specific acceptance at {gate}")
    if phase == "formal" and (stage["ranks"] != 16 or stage["step_limit"] != 0):
        raise ValueError("Formal replay requires an accepted full-horizon sixteen-device shard")
    code = TASK / "code"
    files = [path, code / "anchor_replay.py", code / "anchor_batch.py", code / "campaign.py",
             code / "run_anchor_worker.sh", code / "run_anchor_batch.sh", TASK / "work/performance/asl_records.py",
             PROJECT / "env.sh"]
    if model == "1.5":
        files.append(PROJECT / "bin/with-team-weights-readonly")
    args = [pool / "bin/pool", "submit", "--id", name, "--group", "alpamayo-1121-anchors",
            "--gpus", "16", "--cpus", "128", "--mem-gb", "512", "--priority", "0" if phase == "smoke" else "10",
            "--require-path", "/dev/shm/alpamayo-1121-pool-eligible", "--require-status", f"{gate}=accepted",
            "--stall-seconds", "2400"]
    for file in files:
        args.extend(["--code", file])
    output = WORK / "batches" / name
    args.extend(["--", "/bin/bash", code / "run_anchor_batch.sh", path, output])
    with (plans / f"{name}.submission.json").open("w") as log:
        subprocess.run(args, stdout=log, check=True)
    print(f"{name} {len(cases)} cases", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "formal"))
    parser.add_argument("--attachment", type=Path, required=True)
    parser.add_argument("--gate-version", type=int, default=2)
    args = parser.parse_args()
    jobs = json.loads(args.attachment.read_text())["nodes"]
    full, filtered = inventories()
    panels = {}
    for model in ("edge", "1.5"):
        cases = json.loads((WORK / f"source-{model}.json").read_text())["cases"]
        if (len(cases) != len(full) * len(SEEDS) or {(r["clip_id"], r["seed"]) for r in cases}
                != {(c, s) for c in full for s in SEEDS}):
            raise ValueError(f"Source panel has gaps for {model}")
        if any(r["model"] != model or (r["clip_id"] in filtered) != (r["navigation"] == "recorded")
               or not (Path(r["rollout_directory"]) / "rollout.asl").is_file() for r in cases):
            raise ValueError(f"Inconsistent source for {model}")
        # Exercise both navigation modes and all seeds; these full-horizon runs
        # also form the first sixteen cases of the official capture panel.
        smoke = [r for r in cases if r["navigation"] == "recorded"][:12]
        geometry = [r for r in cases if r["navigation"] == "geometry"]
        geometry.sort(key=lambda r: (not r["edge_empty_geometry_nav"], r["clip_id"], r["seed"]))
        smoke.extend(geometry[:4])
        gate_id = f"alpa1121-anchor-{model}-gate-v{args.gate_version}"
        if args.phase == "smoke":
            submit(gate_id, "smoke", smoke, jobs, WORK / "dsw-v2" / model / "acceptance.json")
        else:
            skip = {r["rollout_uuid"] for r in smoke}
            panels[model] = [r for r in cases if r["rollout_uuid"] not in skip]
    if args.phase == "formal":
        for offset in range(0, len(panels["edge"]), 128):
            for model, rows in panels.items():
                name = f"alpa1121-anchor-{model}-{offset//128:02}-v1"
                gate = WORK / "batches" / f"alpa1121-anchor-{model}-gate-v{args.gate_version}" / "acceptance.json"
                submit(name, "formal", rows[offset:offset+128], jobs, gate)


if __name__ == "__main__":
    main()
