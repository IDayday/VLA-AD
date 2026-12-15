"""Launch a HUGSIM shard and check actual episode artifacts before acceptance."""

import argparse
from contextlib import ExitStack
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
from time import sleep

from common import CAMERAS_BY_MODEL, CANDIDATE_COUNT, PROJECT, WORK, digest, read, seed, write
from plans import key


def check_case(case, path):
    record = read(path)
    if record["status"] != "complete" or any(record[k] != v for k, v in case.items()):
        raise ValueError(f"Unexpected episode identity: {path}")
    session = case["seed"]
    if (record["session_seed"] != session or record["simulator_seed"] != seed(f"HUGSIM_simulator|{case['scenario_id']}")
            or [s["inference_seed"] for s in record["decisions"]] != list(range(session, session+record["frames"]))):
        raise ValueError(f"Wrong seed trace: {path}")
    if not 1 <= record["frames"] <= 400 or len(record["decisions"]) != record["frames"]:
        raise ValueError(f"Wrong episode length: {path}")
    model = case["model"]
    sample_count = CANDIDATE_COUNT[model]
    for step in record["decisions"]:
        forced = step["forced_candidates"]
        count = step.get("candidate_count") if model == "edge-single" else step.get("candidate_count", sample_count)
        if (not 0 <= step["choice"] < sample_count or forced != sorted(set(forced))
                or any(not 0 <= i < sample_count for i in forced)
                or (model == "1.5" and forced) or count != sample_count):
            raise ValueError(f"Invalid trajectory candidate trace: {path}")
    if not any(record["terminal"][k] for k in ("terminated", "truncated")) and record["frames"] != 400:
        raise ValueError(f"Episode ended before a terminal condition: {path}")
    if len(record["first_cameras"]) != len(CAMERAS_BY_MODEL[model]):
        raise ValueError(f"Wrong observed camera count: {path}")
    if (digest(path.with_name("data.pkl")) != record["data_sha256"]
            or digest(path.with_name("OFFICIAL_METRICS.json")) != record["official_metrics_sha256"]):
        raise ValueError(f"Metric or trajectory file changed: {path}")
    scores = read(path.with_name("OFFICIAL_METRICS.json"))
    if not all(math.isfinite(v) and v == scores[k] for k, v in record["raw_official_scores"].items()):
        raise ValueError(f"Invalid raw official scores: {path}")
    return record


def verify(plan_path, output):
    plan = read(plan_path)
    cases = {key(row): row for row in plan["cases"]}
    paths = list((output / "episodes").glob("*/*/*/seed-*/COMPLETE.json"))
    if len(paths) != len(cases):
        raise ValueError(f"Episode coverage {len(paths)}/{len(cases)}: {output}")
    results = []
    for path in paths:
        ident = plan["model"], path.parents[3].name, f"{path.parents[2].name}/{path.parents[1].name}", int(path.parent.name[5:])
        results.append(check_case(cases.pop(ident), path))
    device_logs = list(output.glob("rank-*-device.json"))
    devices = [read(path) for path in device_logs]
    observed = {r["uuid"] for r in devices}
    active_ranks = min(plan["ranks"], len(plan["cases"]))
    if cases or len(devices) != active_ranks or len(observed) != len(devices) or any("PPU" not in r["device"] for r in devices):
        raise ValueError(f"Incorrect device or episode allocation: {output}")
    if {r["device"]["uuid"] for r in results} != observed:
        raise ValueError("Not every allocated PPU produced an episode")
    path = output / "execution.json"
    execution = read(path) if path.is_file() else {}
    if plan["phase"] != "dsw" and (execution.get("task") != plan["id"] or execution["plan_sha256"] != digest(plan_path)):
        raise ValueError("Missing trusted compute-pool execution identity")
    result = {"status": "accepted", "model": plan["model"], "phase": plan["phase"], "ranks": plan["ranks"],
              "rollouts": len(results), "frames": sum(r["frames"] for r in results), "devices": sorted(observed),
              "active_ranks": active_ranks,
              "execution": execution}
    write(output / "acceptance.json", result)
    print(result, flush=True)
    return result


def stop(signum, frame):
    raise KeyboardInterrupt


def run(plan_path, output):
    plan = read(plan_path)
    node = socket.gethostname()
    task = os.environ["COMPUTE_POOL_TASK"]
    if (task != plan["id"] or node != os.environ["COMPUTE_POOL_NODE"]
            or node.removesuffix("-master-0") not in plan["eligible_jobs"]):
        raise ValueError(f"Unexpected DLC execution node {node}")
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if len(devices) != plan["ranks"] or len(set(devices)) != 16 or "" in devices:
        raise ValueError("The HUGSIM shard needs sixteen distinct allocations")
    cores = sorted(os.sched_getaffinity(0))
    if len(cores) < len(devices):
        raise ValueError("Insufficient CPU cores for sixteen separate ranks")
    output.mkdir(parents=True, exist_ok=False)
    write(output / "execution.json", {"task": task, "node": node, "devices": devices,
                                       "plan_sha256": digest(plan_path)})
    sys.path.insert(0, str(PROJECT.parent / "compute-pool"))
    from poollib.monitor import progress

    running = []
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        with ExitStack() as opened:
            active_ranks = min(len(devices), len(plan["cases"]))
            for i, device in enumerate(devices[:active_ranks]):
                affinity = ",".join(map(str, cores[i::len(devices)]))
                log = opened.enter_context((output / f"rank-{i:02}.log").open("x"))
                argv = ["taskset", "-c", affinity, "bash", Path(__file__).with_name("run_sim.sh"),
                        plan_path, output, "--rank", str(i)]
                running.append(subprocess.Popen(argv, env=dict(os.environ, CUDA_VISIBLE_DEVICES=device),
                                                stdout=log, stderr=subprocess.STDOUT))
            while any(task.poll() is None for task in running):
                count = sum(1 for _ in (output / "episodes").glob("*/*/*/seed-*/COMPLETE.json"))
                progress(count, len(plan["cases"]), "hugsim_closed_loop")
                codes = [task.poll() for task in running]
                if plan["phase"] == "gate" and any(r not in (None, 0) for r in codes):
                    raise RuntimeError(f"HUGSIM 16-card smoke failed; see rank logs: {codes}")
                sleep(15)
            if any(task.wait() != 0 for task in running):
                raise RuntimeError("HUGSIM shard has failed ranks; completed episode receipts are usable")
    finally:
        for task in running:
            if task.poll() is None:
                task.terminate()
        for task in running:
            task.wait()
    verify(plan_path, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "verify"))
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plan, output = args.plan.resolve(), args.output.resolve()
    if not plan.is_relative_to(WORK) or not output.is_relative_to(WORK):
        parser.error("HUGSIM plans and artifacts must be under this stage's work path")
    (run if args.command == "run" else verify)(plan, output)
