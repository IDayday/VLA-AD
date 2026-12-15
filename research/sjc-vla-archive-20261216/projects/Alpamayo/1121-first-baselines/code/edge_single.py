"""Stage, audit and aggregate the AlpaSim Edge single-candidate comparison."""

import argparse
import asyncio
from collections import Counter
from contextlib import aclosing
from datetime import datetime, timedelta, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from uuid import uuid4

from aggregate_campaign import aggregate, read_receipts
from campaign import PROJECT, SEEDS, TASK, digest, inventories, stage, use_common_torch, write_json


WORK = TASK / "work/edge-single"
QUEUE = PROJECT.parent / "compute-pool/pools/main"
ATTACHMENT = TASK / "work/node-rotation-20261122T1521Z/attachment.json"
ORIGINAL = TASK / "work/aggregation/final-913/campaign-metrics.json"
NAVIGATIONS = ("recorded", "geometry")
VARIANT = "edge-single"
GATES = {nav: f"alpa1121-{VARIANT}-gate-{nav}-v1" for nav in NAVIGATIONS}


def read(path):
    return json.loads(path.read_text())


def batch_root(task):
    return WORK / "dlc" / task


def terminal(task):
    for directory in ("results", "invalid"):
        path = QUEUE / directory / f"{task}.json"
        if path.is_file():
            return read(path)
    return None


def roster():
    approved = read(ATTACHMENT)["nodes"]
    now = datetime.now(timezone.utc)
    valid = []
    for job, row in approved.items():
        binding = read(QUEUE / "bindings" / f"{row['node']}.json")
        if (binding["status"], binding["instance_id"]) == ("BOUND", job):
            if datetime.fromisoformat(binding["expires_at"]) > now:
                valid.append(job)
    if not valid:
        raise RuntimeError("No approved DLC bindings remain active")
    return valid


def stage_batch(path, cases, ranks, nav, jobs=()):
    if path.exists():
        plan = read(path)
        if (plan["cases"], plan["ranks"], plan["navigation"], plan["policy_variant"]) != (cases, ranks, nav, VARIANT):
            raise ValueError(f"Existing plan differs from the requested trial: {path}")
        return
    stage(path, "edge", cases, ranks, nav, edge_empty_geometry_nav=nav == "geometry")
    plan = read(path)
    plan.update(policy_variant=VARIANT, eligible_jobs=sorted(jobs))
    write_json(path, plan)


def stage_dsw():
    _, filtered = inventories()
    repair = read(TASK / "work/acceptance/edge-geometry-remediation.json")["repaired_cases"][0]
    examples = {"recorded": {"clip_id": next(iter(filtered)), "seed": SEEDS[0]},
                "geometry": {"clip_id": repair["clip_id"], "seed": repair["seed"]}}
    for nav, case in examples.items():
        path = WORK / f"dsw-{nav}-v1/plan.json"
        stage_batch(path, [case], 1, nav)
        print(path, flush=True)


async def audit_asl(row):
    from alpasim_utils.logs import async_read_pb_log

    path = Path(row["rollout_directory"]) / "rollout.asl"
    seeds, plans, controller_steps = [], 0, 0
    async with aclosing(async_read_pb_log(str(path), raise_on_malformed=True)) as events:
        async for event in events:
            kind = event.WhichOneof("log_entry")
            if kind == "driver_session_request":
                request = event.driver_session_request
                seeds.append((request.session_uuid, request.random_seed))
            elif kind == "driver_return":
                response = event.driver_return
                candidates = response.debug_info.sampled_trajectories
                if response.trajectory.poses or candidates:
                    if len(candidates) != 1 or not response.trajectory.poses or candidates[0] != response.trajectory:
                        raise ValueError(f"{path}: expected candidate 0 alone in the actual drive response")
                    plans += 1
            elif kind == "controller_request":
                request = event.controller_request
                if not request.coerce_dynamic_state and request.planned_trajectory_in_rig.poses:
                    controller_steps += 1
    if seeds != [(row["rollout_uuid"], row["seed"])] or plans < 1 or controller_steps < 1:
        raise ValueError(f"{path}: wrong session seed or missing closed-loop plans")
    return {"planning_steps": plans, "controller_steps": controller_steps}


def check_config(plan, output):
    from run_batch import load_yaml

    if (plan["model"], plan["policy_variant"]) != ("edge", VARIANT):
        raise ValueError(f"Unexpected trial variant in {output}")
    config = TASK / "config/edge"
    if any(digest(config / name) != sha for name, sha in plan["configs"].items()):
        raise ValueError("Frozen Edge source configuration changed")
    expected = load_yaml(config / "driver-config.yaml")
    expected["model"]["num_trajectory_samples"] = 1
    expected["model"]["trajectory_selection"]["strategy"] = "ALWAYS_FIRST"
    for rank in output.glob("rank-*"):
        if load_yaml(rank / "driver-config.yaml") != expected:
            raise ValueError(f"Driver configuration differs from the two intended overrides: {rank}")
        model = load_yaml(rank / "hydra-driver/.hydra/config.yaml")["model"]
        if (model["num_trajectory_samples"], model["trajectory_selection"]["strategy"],
                model["force_determinism"]) != (1, "ALWAYS_FIRST", True):
            raise ValueError(f"Unexpected effective Hydra configuration: {rank}")


def observed_devices(output, allocation):
    devices = {}
    for slot in allocation:
        log = (output / f"rank-{int(slot):02}/device.log").read_text()
        match = re.search(r"uuid=([0-9a-f-]+)", log)
        if not match or "PPU" not in log:
            raise ValueError(f"Missing actual PPU identity for {output} rank {slot}")
        devices[slot] = match.group(1)
    if len(set(devices.values())) != len(allocation):
        raise ValueError(f"Duplicate PPU identities in {output}")
    return devices


async def verify(output, require_dlc):
    from audit_edge_geometry import fallback_steps
    from verify_batch import verify as verify_baseline

    plan = read(output / "batch.json")
    check_config(plan, output)
    target = output.parent / "acceptance"
    if not (target / "acceptance.json").is_file():
        await verify_baseline(output, target, require_dlc)
    standard = read(target / "acceptance.json")
    devices = observed_devices(output, standard["devices"])
    rows = standard["rollouts"]
    traces = [await audit_asl(row) for row in rows]
    fallback = fallback_steps(output.glob("rank-*/driver.log"), {row["rollout_uuid"] for row in rows})
    write_json(target / "single-candidate.json",
               {**standard, "policy_variant": VARIANT, "navigation": plan["navigation"],
                "rollouts": [{**row, **trace} for row, trace in zip(rows, traces, strict=True)],
                "actual_ppu_uuids": devices, "fallback_steps": sum(map(len, fallback.values()))})


def acceptance(path, nav, ranks):
    row = read(path)
    if (row["status"], row["policy_variant"], row["navigation"], len(row["actual_ppu_uuids"])) != (
            "accepted", VARIANT, nav, ranks):
        raise ValueError(f"Missing trial-specific real acceptance: {path}")
    return row


def submit(task, cases, nav, jobs, gate=None):
    directory = batch_root(task)
    if (QUEUE / "tasks" / f"{task}.json").is_file():
        return
    stage_batch(directory / "plan.json", cases, 16, nav, jobs)
    cmd = [sys.executable, "-B", TASK / "code/queue_batch.py", task, directory / "plan.json", directory / "run"]
    cmd += ["--phase", "formal", "--accepted", gate] if gate else ["--phase", "smoke"]
    receipt = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True)
    write_json(directory / "submission.json", json.loads(receipt.stdout))
    print(task, nav, len(cases), flush=True)


def enqueue_gates(jobs):
    full, filtered = inventories()
    for nav in NAVIGATIONS:
        local = WORK / f"dsw-{nav}-v1/acceptance/single-candidate.json"
        acceptance(local, nav, 1)
        clips = list(filtered) if nav == "recorded" else [clip for clip in full if clip not in filtered]
        cases = [{"clip_id": clip, "seed": SEEDS[i % len(SEEDS)]} for i, clip in enumerate(clips[:16])]
        submit(GATES[nav], cases, nav, jobs)


def recorded_rows():
    complete, active = [], set()
    for path in sorted((WORK / "dlc").glob("*/plan.json")):
        task = path.parent.name
        if not (QUEUE / "tasks" / f"{task}.json").is_file():
            continue
        result = terminal(task)
        if result:
            output = path.parent / "run"
            if (result["status"] in {"COMPLETE", "FAILED"} and output.is_dir()
                    and (task not in GATES.values() or result["status"] == "COMPLETE")):
                tagged = read(output / "execution.json")
                if (tagged["pool_task"] != task or tagged["pool_node"] != result["node"]
                        or tagged["plan_sha256"] != digest(path) or digest(output / "batch.json") != digest(path)):
                    raise ValueError(f"Batch does not match its compute-pool execution: {task}")
                complete.append(output)
        else:
            active.update((r["clip_id"], r["seed"]) for r in read(path)["cases"])
    return read_receipts(complete), active


def enqueue_formal(jobs):
    gates = {}
    for nav in NAVIGATIONS:
        task = GATES[nav]
        if (terminal(task) or {}).get("status") != "COMPLETE":
            raise RuntimeError(f"Wait for 16-card acceptance of {task}")
        gates[nav] = batch_root(task) / "acceptance/single-candidate.json"
        acceptance(gates[nav], nav, 16)
    full, filtered = inventories()
    complete, active = recorded_rows()
    used = {(clip, seed) for _, seed, clip in complete} | active
    for nav in NAVIGATIONS:
        clips = [clip for clip in full if (clip in filtered) == (nav == "recorded")
                 and any((clip, seed) not in used for seed in SEEDS)]
        for offset in range(0, len(clips), 64):
            cases = [{"clip_id": clip, "seed": seed} for clip in clips[offset:offset+64]
                     for seed in SEEDS if (clip, seed) not in used]
            task = f"alpa1121-{VARIANT}-{nav}-{uuid4().hex[:10]}"
            submit(task, cases, nav, jobs, gates[nav])


async def audit_panel(rows, baseline, filtered):
    versions = baseline["rpc_version_tags"]["edge"]
    totals = Counter()
    track = None
    if os.getenv("COMPUTE_POOL_RUN_DIR"):
        sys.path.insert(0, str(PROJECT.parent / "compute-pool"))
        from poollib.monitor import progress

        track = progress
    for count, ((_, seed, clip), row) in enumerate(sorted(rows.items()), 1):
        nav = "recorded" if clip in filtered else "geometry"
        if (row["policy_variant"], row["seed"], row["navigation"]) != (VARIANT, seed, nav):
            raise ValueError(f"Unexpected policy variant, seed, or navigation for {clip}")
        if any(row[service] != version for service, version in versions.items()):
            raise ValueError(f"Frozen AlpaSim or driver version changed for {clip}")
        totals.update(await audit_asl(row))
        if track and (count == 1 or count % 32 == 0 or count == len(rows)):
            track(count, len(rows), "audit_single_candidate_asl")
    return dict(totals)


def summarize(output):
    full, filtered = inventories()
    rows, active = recorded_rows()
    expected = {("edge", seed, clip) for clip in full for seed in SEEDS}
    if rows.keys() != expected or active:
        raise ValueError(f"Single-candidate panel requires all {len(expected)} cases, found {len(rows)}")
    baseline = read(ORIGINAL)
    selected = {"public913": set(full), "eval875": set(filtered), "excluded38": set(full) - set(filtered)}
    if any(set(baseline["paired_clips"][k]) != v for k, v in selected.items()):
        raise ValueError("The archived baseline has a different scene cohort")
    audit = asyncio.run(audit_panel(rows, baseline, filtered))
    cfg = TASK / "config/edge/eval-config.yaml"
    metrics = ("Scene Score (0-1)", "At-fault Incident Distance (km)")
    groups = {}
    for cohort, clips in selected.items():
        groups[cohort] = {}
        for label, seeds in [("all-seeds", SEEDS), *((str(seed), (seed,)) for seed in SEEDS)]:
            result = aggregate([rows["edge", seed, clip] for seed in seeds for clip in sorted(clips)],
                               output / cohort / label, cfg)
            original = baseline["results"][cohort]
            comparisons = {"edge_six_minus_single": (original["edge"][label], result),
                           "edge_single_minus_1_5": (result, original["1.5"][label])}
            deltas = {comparison: {m: x[m] - y[m] if x[m] is not None and y[m] is not None else None
                                   for m in metrics} for comparison, (x, y) in comparisons.items()}
            groups[cohort][label] = {"edge_single": result, "edge_six": original["edge"][label],
                                    "alpamayo_1_5": original["1.5"][label], "difference": deltas}
    write_json(output / "summary.json", {"status": "accepted", "rollouts": len(rows), "audit": audit, "results": groups})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("dsw-plan", "verify", "gate", "formal", "summarize"))
    parser.add_argument("path", type=Path, nargs="?")
    parser.add_argument("--require-dlc", action="store_true")
    args = parser.parse_args()
    if args.command == "dsw-plan":
        stage_dsw()
        return
    if args.command in {"verify", "summarize"}:
        if args.path is None or not args.path.resolve().is_relative_to(WORK):
            parser.error("Use a path under the single-candidate work directory")
        use_common_torch()
        if args.command == "verify":
            asyncio.run(verify(args.path.resolve(), args.require_dlc))
        else:
            summarize(args.path.resolve())
        return
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / ".dispatch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        (enqueue_gates if args.command == "gate" else enqueue_formal)(roster())


if __name__ == "__main__":
    main()
