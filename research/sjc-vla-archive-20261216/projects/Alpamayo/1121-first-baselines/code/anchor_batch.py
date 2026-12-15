"""Launch and verify one 16-PPU action-anchor replay shard on the public compute pool."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
from time import sleep

from campaign import PROJECT, TASK, write_json


WORK = TASK / "work/representations"


def inspect_cache(path, case, limit):
    with path.open("rb") as file:
        size, = struct.unpack("<Q", file.read(8))
        if not 0 < size <= 2**20:
            raise ValueError(f"Invalid tensor header: {path}")
        header = json.loads(file.read(size))
    meta = header.pop("__metadata__")
    for key in ("model", "seed", "clip_id", "rollout_uuid", "navigation"):
        if meta[key] != str(case[key]):
            raise ValueError(f"Wrong {key} in {path}")
    count, width = (6, 2048) if case["model"] == "edge" else (1, 4096)
    steps, candidates, hidden = header["hidden"]["shape"]
    if not steps or (limit and steps != limit) or (candidates, hidden) != (count, width):
        raise ValueError(f"Wrong hidden dimensions in {path}")
    if (header["hidden"]["dtype"] != "BF16" or int(meta["step_limit"]) != limit
            or meta["layer"] != "vlm.model.language_model.norm"):
        raise ValueError(f"Wrong extraction format in {path}")
    for key in ("timestamp_us", "inference_seed", "original_selected", "replay_selected"):
        if header[key]["shape"] != [steps]:
            raise ValueError(f"Wrong shape for {key} in {path}")
    if any(header[key]["shape"] != [steps, count] for key in ("anchor_column", "anchor_valid", "candidate_matches_asl")):
        raise ValueError(f"Missing candidate metadata in {path}")
    payload = max(entry["data_offsets"][1] for entry in header.values())
    if path.stat().st_size != 8 + size + payload:
        raise ValueError(f"Truncated tensor file {path}")
    return steps


def verify(plan, output):
    expected = {case["rollout_uuid"]: case for case in plan["cases"]}
    if len(expected) != len(plan["cases"]) or {p.stem for p in output.glob("*.safetensors")} != expected.keys():
        raise ValueError(f"Missing, extra or duplicated rollout in {output}")
    steps = sum(inspect_cache(output / f"{uid}.safetensors", case, plan["step_limit"])
                for uid, case in expected.items())
    return {"model": plan["model"], "rollouts": len(expected), "steps": steps,
            "ranks": plan["ranks"], "step_limit": plan["step_limit"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    job = os.environ["COMPUTE_POOL_TASK"]
    node = socket.gethostname()
    if node != os.environ["COMPUTE_POOL_NODE"] or node.removesuffix("-master-0") not in plan["eligible_jobs"]:
        raise ValueError(f"Unexpected execution node: {node}")
    output = args.output.resolve()
    if not output.is_relative_to(WORK) or not args.plan.resolve().is_relative_to(WORK):
        raise ValueError("Phase-four plans and outputs belong under work/representations")
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    cores = sorted(os.sched_getaffinity(0))
    if len(set(devices)) != 16 or plan["ranks"] != len(devices) or len(cores) < 16:
        raise ValueError("A capture shard needs sixteen assigned devices and distinct CPU affinities")
    output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(PROJECT.parent / "compute-pool"))
    from poollib.monitor import progress
    processes = []
    ids = {}
    try:
        with ExitStack() as logs:
            for rank, device in enumerate(devices):
                affinity = cores[rank::16]
                ids[str(rank)] = {"device": device, "cpu_ids": affinity}
                log = logs.enter_context((output / f"rank-{rank:02}.log").open("x"))
                command = ["taskset", "-c", ",".join(map(str, affinity)), "/bin/bash",
                           TASK / "code/run_anchor_worker.sh", plan["model"], args.plan, output,
                           "--rank", str(rank)]
                processes.append(subprocess.Popen(command, env=dict(os.environ, CUDA_VISIBLE_DEVICES=device),
                                                  stdout=log, stderr=subprocess.STDOUT))
            write_json(output / "execution.json", {"task": job, "node": node, "allocation": ids,
                       "plan_sha256": hashlib.sha256(args.plan.read_bytes()).hexdigest()})
            while any(proc.poll() is None for proc in processes):
                if any(proc.returncode not in (None, 0) for proc in processes):
                    raise RuntimeError("A rank failed; see the rank logs")
                progress(sum(1 for _ in output.glob("*.safetensors")), len(plan["cases"]), "replay_and_cache")
                sleep(15)
            if any(proc.wait() for proc in processes):
                raise RuntimeError("A rank failed; see the rank logs")
    finally:
        for proc in processes:
            if proc.poll() is None:
                proc.terminate()
        for proc in processes:
            proc.wait()
    receipt = verify(plan, output)
    device_records = [json.loads(p.read_text()) for p in output.glob("rank-*-device.json")]
    if len({r["uuid"] for r in device_records}) != 16 or any("PPU" not in r["name"] for r in device_records):
        raise ValueError("The sixteen rank workers did not observe sixteen distinct PPUs")
    write_json(output / "acceptance.json", dict(receipt, status="accepted", task=job, node=node))


if __name__ == "__main__":
    main()
