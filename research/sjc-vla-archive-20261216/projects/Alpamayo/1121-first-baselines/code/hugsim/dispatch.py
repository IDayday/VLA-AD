"""Queue deterministic HUGSIM shards after real DSW or 16-PPU acceptance."""

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

from batch import check_case
from common import BASE_MODELS, FROZEN, MODELS, PROJECT, RUNTIME, SOURCE, TASK, WEIGHT_MODEL, WORK, read
from plans import gate_plan, key, make_plan, matrix, population


POOL = PROJECT.parent / "compute-pool"
GROUP = "alpamayo-1121-hugsim"


def eligible(attachment):
    sys.path.insert(0, str(POOL))
    from poollib.common import read as pool_read

    queue = POOL / "pools/main"
    now = datetime.now(timezone.utc)
    jobs, ready = {}, []
    for job, row in read(attachment)["nodes"].items():
        node = row["node"]
        binding = pool_read(queue / "bindings" / f"{node}.json")
        if (binding.get("status") != "BOUND" or binding.get("instance_id") != job
                or datetime.fromisoformat(binding["expires_at"]) <= now):
            continue
        jobs[job] = node
        live = pool_read(queue / "nodes" / node / "LIVE.json")
        if (live.get("instance_id") == job and live.get("status") in {"READY_IDLE", "COMPUTING"}
                and live.get("unresolved") == []
                and now - datetime.fromisoformat(live["time"]) <= timedelta(minutes=2)):
            ready.append(job)
    if not ready:
        raise ValueError("No verified live nodes from the approved replacement roster")
    return jobs


def submit(plan, gate, priority):
    row = read(plan)
    acceptance = read(gate)
    is_gate = row["phase"] == "gate"
    if (acceptance["status"] != "accepted" or acceptance["model"] != row["model"]
            or acceptance["ranks"] != (1 if is_gate else 16)):
        raise ValueError(f"Missing model-specific acceptance: {gate}")
    task = plan.stem
    output = WORK / "batches" / task
    registered = POOL / "pools/main/tasks" / f"{task}.json"
    if registered.is_file():
        return
    code = Path(__file__).parent
    watched = [plan, code / "batch.py", code / "common.py", code / "plans.py", code / "simulator.py",
               code / "actor.py", code / "run_sim.sh", TASK / "config" / WEIGHT_MODEL[row["model"]] / "driver-config.yaml",
               SOURCE / "sim/hugsim_env/envs/hug_sim.py", SOURCE / "sim/utils/sim_utils.py",
               SOURCE / "sim/utils/score_calculator.py", FROZEN / "hg_common.py", FROZEN / "hg_controller_diagnosis.py",
               PROJECT / "env.sh", RUNTIME / "manifest.json"]
    watched += list((RUNTIME / "native/gsplat").glob("*.so"))
    if row["phase"] == "repair" or row["model"] == "edge-single":
        watched.append(code / "nav_endpoint.py")
    if row["model"] == "1.5":
        watched.append(PROJECT / "bin/with-team-weights-readonly")
    argv = [POOL / "bin/pool", "submit", "--id", task, "--group", GROUP, "--gpus", "16", "--cpus", "128",
            "--mem-gb", "512", "--priority", str(priority), "--stall-seconds", "2400",
            "--require-path", "/dev/shm/alpamayo-1121-pool-eligible", "--require-status", f"{gate}=accepted"]
    for file in watched:
        argv.extend(["--code", file])
    argv.extend(["--", "/usr/local/bin/python3", "-B", code / "batch.py", "run", plan, output])
    with plan.with_suffix(".submission.json").open("x") as log:
        subprocess.run(argv, stdout=log, check=True)
    print(task, len(row["cases"]), flush=True)


def dispatch(phase, rows, jobs, dsw_revision, gate_revision, selected_model):
    models = (selected_model,) if selected_model else BASE_MODELS
    all_cases = matrix(rows, models)
    if phase == "repair":
        repair(all_cases, models, jobs, gate_revision)
        return
    pending, gates = {}, {}
    for model in models:
        if phase == "gate":
            plan = gate_plan(rows, model, jobs, gate_revision)
            gate = WORK / "batches" / f"dsw-{model}-v{dsw_revision}" / "acceptance.json"
            submit(plan, gate, priority=0)
        else:
            plan = WORK / "plans" / f"alpa1121-hugsim-{model}-gate-v{gate_revision}.json"
            gates[model] = WORK / "batches" / plan.stem / "acceptance.json"
            smoke_keys = {key(row) for row in read(plan)["cases"]}
            pending[model] = [row for row in all_cases if row["model"] == model and key(row) not in smoke_keys]
    if phase != "formal":
        return
    batch_size = 128
    for offset in range(0, max(map(len, pending.values())), batch_size):
        for model, cases in pending.items():
            name = f"alpa1121-hugsim-{model}-{offset//batch_size:02}-v1"
            plan = make_plan(name, cases[offset:offset+batch_size], 16, "formal", jobs)
            submit(plan, gates[model], priority=5 if offset == 0 else 10)


def repair(all_cases, models, jobs, gate_revision):
    queue = POOL / "pools/main"
    complete = set()
    expected = {key(case): case for case in all_cases}
    for path in sorted((WORK / "plans").glob("alpa1121-hugsim-*.json")):
        if path.name.endswith(".submission.json"):
            continue
        plan = read(path)
        if plan["model"] not in models:
            continue
        if plan["phase"] == "gate" and not path.stem.endswith(f"-gate-v{gate_revision}"):
            continue
        terminal = queue / "results" / path.name
        invalid = queue / "invalid" / path.name
        if not terminal.is_file() and not invalid.is_file():
            raise ValueError(f"Wait for the earlier shard to reach a terminal state: {path.stem}")
        if not terminal.is_file():
            continue
        result = read(terminal)
        if result["status"] not in {"COMPLETE", "FAILED"}:
            raise ValueError(f"Unexpected shard terminal state: {result}")
        for case in plan["cases"]:
            identity = key(case)
            if expected.get(identity) != case:
                raise ValueError(f"Unexpected case in {path}: {identity}")
            receipt = (WORK / "batches" / path.stem / "episodes" / case["controller"] /
                       case["scenario_id"] / f"seed-{case['seed']}" / "COMPLETE.json")
            if not receipt.is_file():
                continue
            if identity in complete:
                raise ValueError(f"Duplicate pre-existing case: {identity}")
            check_case(case, receipt)
            complete.add(identity)
    for model in models:
        gate = WORK / "batches" / f"alpa1121-hugsim-{model}-gate-v{gate_revision}" / "acceptance.json"
        missing = [row for row in all_cases if row["model"] == model and key(row) not in complete]
        for i in range(0, len(missing), 128):
            name = f"alpa1121-hugsim-{model}-repair-{uuid4().hex[:10]}"
            plan = make_plan(name, missing[i:i+128], 16, "repair", jobs)
            submit(plan, gate, priority=5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("gate", "formal", "repair"))
    parser.add_argument("attachment", type=Path)
    parser.add_argument("--dsw-revision", type=int, default=1)
    parser.add_argument("--gate-revision", type=int, default=1)
    parser.add_argument("--model", "--gate-model", choices=MODELS)
    args = parser.parse_args()
    dispatch(args.phase, population(), eligible(args.attachment), args.dsw_revision, args.gate_revision, args.model)
