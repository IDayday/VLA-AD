"""Replay deterministic NAVTEST cases from raw RGB with frozen public Qwen weights."""

import argparse
from contextlib import contextmanager
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from time import monotonic
from unittest.mock import patch

import numpy as np
import torch
import transformers

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from inputs_v1 import BINDING, QWEN_BASE, digest, file_bytes, finite_plan, read_json, source_groups
from score_v1 import atomic_bytes, encode

QWEN = QWEN_BASE.parent
MODEL = QWEN / "weights/Qwen-Drive-1.0-4B"
QUERIES = QWEN_BASE / "resources/nav-queries.json"
HEADS = ("il", "rl")
SEED = 20261122
SAMPLE_SALT = "navtest-public-replay-16-v1"
sys.path.insert(0, str(QWEN_BASE / "code"))
from audit import CaptureTurn, RecordedPolicy
from nav_input import load_scene


def salted(value):
    return hashlib.sha256(f"{SAMPLE_SALT}:{value}".encode()).digest()


def select(count):
    by_session = {}
    for row in read_json(BINDING)["TEST"]:
        by_session.setdefault(re.sub(r"_\d+_\d+$", "", row["log_name"]), []).append(row)
    if count > len(by_session):
        raise ValueError("Replay budget exceeds disjoint acquisition sessions")
    sessions = sorted(by_session, key=salted)[:count]
    return [min(by_session[session], key=lambda row: salted(row["token"])) for session in sessions]


def archived(rows):
    result = {}
    for group in source_groups("TEST", rows, HEADS, group_size=16):
        path = group["qwen_path"]
        payload = file_bytes(path)
        identity = digest(payload)
        if identity != group["qwen_sha256"]:
            raise ValueError(f"Failed authenticating archived {path}")
        expected = {r["query"] for r in group["rows"]}
        for line in gzip.decompress(payload).splitlines():
            row = json.loads(line)
            key = row["query"], row["model"]
            if key[0] not in expected or row["seed"] != SEED:
                continue
            if key in result:
                raise ValueError(f"Duplicate archive {key}")
            result[key] = row, str(path), identity
    if result.keys() != {(r["query"], head) for r in rows for head in HEADS}:
        raise ValueError("Archived baseline missing a paired head or token")
    return result


@contextmanager
def active_heads(policy, heads):
    old = policy.experts
    policy.experts = {head: old[head] for head in heads}
    try:
        yield
    finally:
        policy.experts = old


def replay(policy, scene, inputs, heads, force=None):
    phase_seconds = {"prefix_s": 0.0, "actions_s": []}
    prefill = CaptureTurn.prefill
    plan = policy.model._plan_from_cache

    def measure_prefill(capture, *args, **kwargs):
        torch.cuda.synchronize()
        start = monotonic()
        result = prefill(capture, *args, **kwargs)
        torch.cuda.synchronize()
        phase_seconds["prefix_s"] += monotonic() - start
        return result

    def measure_plan(*args, **kwargs):
        torch.cuda.synchronize()
        start = monotonic()
        result = plan(*args, **kwargs)
        torch.cuda.synchronize()
        phase_seconds["actions_s"].append(monotonic() - start)
        return result

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = monotonic()
    with (active_heads(policy, heads), patch.object(CaptureTurn, "prefill", measure_prefill),
          patch.object(policy.model, "_plan_from_cache", measure_plan)):
        answers, _ = policy.recorded(scene, (SEED,), inputs=inputs, force=force)
    torch.cuda.synchronize()
    runtime = {"total_s": monotonic() - start, "prefix_s": phase_seconds["prefix_s"],
               "actions_s": dict(zip(heads, phase_seconds["actions_s"], strict=True)),
               "peak_allocated_gib_with_both_heads_resident": torch.cuda.max_memory_allocated() / 2**30}
    return {head: answers[head, SEED] for head in heads}, runtime


def compare(new, prior):
    plan, turn = new
    old_plan = finite_plan(prior["native_trajectory"], 50)
    current = finite_plan(plan, 50)
    delta = current - old_plan
    angle = np.arctan2(np.sin(delta[:, 2]), np.cos(delta[:, 2]))
    return {"same_processed_input": turn["processed_input_sha256"] == prior["processed_input_sha256"],
            "same_generated_ids": turn["generated_token_ids"] == prior["generated_token_ids"],
            "same_closed_ids": turn["closed_assistant_token_ids"] == prior["closed_assistant_token_ids"],
            "same_diffusion_noise": turn["expert_noise_sha256"] == prior["expert_noise_sha256"],
            "native_exact": bool(np.array_equal(current, old_plan)),
            "submitted_exact": bool(np.array_equal(current[4:40:5], old_plan[4:40:5])),
            "max_native_xy_m": float(np.linalg.norm(delta[:, :2], axis=1).max()),
            "max_native_yaw_rad": float(np.abs(angle).max()),
            "max_submitted_xy_m": float(np.linalg.norm(delta[4:40:5, :2], axis=1).max()),
            "max_submitted_yaw_rad": float(np.abs(angle[4:40:5]).max())}


def raw_result(reply):
    plan, turn = reply
    return {"native_trajectory": plan.tolist(), "submitted_trajectory": plan[4:40:5].tolist(), "turn": turn}


def timing_summary(timings):
    return {"median": float(np.median(timings)), "p90": float(np.quantile(timings, 0.9)), "max": max(timings)}


def run_case(policy, query, entry, references, dual_first):
    start = monotonic()
    scene, observation = load_scene(query)
    inputs = policy.prepare(scene)
    prepare_s = monotonic() - start
    configs = (HEADS, ("rl",)) if dual_first else (("rl",), HEADS)
    runs = {heads: replay(policy, scene, inputs, heads) for heads in configs}
    dual, dual_timing = runs[HEADS]
    single, single_timing = runs[("rl",)]
    if dual["il"][1]["closed_assistant_token_ids"] != dual["rl"][1]["closed_assistant_token_ids"]:
        raise ValueError("The two action heads did not share one assistant prefix")
    comparisons = {head: compare(dual[head], references[head][0]) for head in HEADS}
    within = compare(single["rl"], {**dual["rl"][1], "native_trajectory": dual["rl"][0]})
    if not all(x["same_processed_input"] and x["same_diffusion_noise"] for x in comparisons.values()):
        raise ValueError(f"Replayed input or noise differs from archive at {entry['token']}: {comparisons}")
    forced = None
    if not comparisons["rl"]["same_generated_ids"]:
        forced_output, _ = replay(policy, scene, inputs, HEADS, force=references["rl"][0]["generated_token_ids"])
        forced = {head: {"comparison": compare(forced_output[head], references[head][0]),
                         "fresh": raw_result(forced_output[head])} for head in HEADS}
    return {"token": entry["token"], "query": entry["query"], "log_id": entry["log_name"], "seed": SEED,
            "inputs": observation, "preparation_s": prepare_s, "single_rl_timing": single_timing,
            "dual_timing": dual_timing, "dual_first": dual_first, "single_rl": raw_result(single["rl"]),
            "single_vs_dual_rl": within, "forced_archived_prefix": forced,
            "dual_heads": {head: {"fresh": raw_result(dual[head]), "comparison": comparisons[head],
                                  "archive_path": references[head][1], "archive_sha256": references[head][2],
                                  "archive_sample_id": references[head][0]["sample_id"]} for head in HEADS}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenes", type=int, default=16, choices=range(1, 17))
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / "results") or torch.cuda.device_count() != 1:
        parser.error("Use task-local outputs and bind the single authorized DSW accelerator")
    torch.set_num_threads(1)
    started = monotonic()
    rows = select(args.scenes)
    references, queries = archived(rows), read_json(QUERIES)
    output.mkdir(parents=True, exist_ok=True)
    manifest = read_json(MODEL / "manifest.json")
    properties = torch.cuda.get_device_properties(0)
    selected = [{**row, "session": re.sub(r"_\d+_\d+$", "", row["log_name"])} for row in rows]
    protocol = {"population": "official NAVTEST", "selector": SAMPLE_SALT, "cases": selected, "seed": SEED,
                "weights": {"repo": manifest["repo"], "revision": manifest["revision"],
                            "manifest_sha256": digest(file_bytes(MODEL / "manifest.json"))},
                "runtime": {"python": sys.version.split()[0], "torch": torch.__version__, "cuda_abi": torch.version.cuda,
                            "transformers": transformers.__version__, "device": properties.name,
                            "assigned_device": os.environ.get("CUDA_VISIBLE_DEVICES")},
                "files_sha256": {str(p): digest(file_bytes(p)) for p in (Path(__file__), BINDING, QUERIES,
                                    QWEN_BASE / "code/audit.py", QWEN_BASE / "code/nav_input.py")}}
    frozen = encode(protocol)
    binding = digest(frozen)
    with (output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = output / "protocol.json"
        if path.exists() and file_bytes(path) != frozen:
            raise ValueError("Replay protocol changed")
        if not path.exists():
            atomic_bytes(path, frozen)
        before_model = monotonic()
        policy = RecordedPolicy("il", both=True, weights=MODEL)
        torch.cuda.synchronize()
        load_s = monotonic() - before_model
        # Warm the established inference path with the first declared case before timing it.
        scene, _ = load_scene(queries[rows[0]["query"]])
        policy.recorded(scene, (SEED,))
        torch.cuda.synchronize()
        records = []
        for index, row in enumerate(rows):
            q = row["query"]
            filename = output / f"{index:02d}-{row['token']}.json"
            if filename.exists():
                receipt = read_json(filename)
                if (receipt["protocol_sha256"], receipt["token"]) != (binding, row["token"]):
                    raise ValueError("Replay checkpoint changed")
            else:
                receipt = run_case(policy, queries[q], row, {head: references[(q, head)] for head in HEADS}, bool(index % 2))
                receipt["protocol_sha256"] = binding
                atomic_bytes(filename, encode(receipt))
            records.append(receipt)
            print(f"Replayed {index+1}/{len(rows)} {row['token']} in {monotonic()-started:.1f}s", flush=True)
        parity = {}
        for head in HEADS:
            values = [x["dual_heads"][head]["comparison"] for x in records]
            parity[head] = {key: sum(row[key] for row in values) for key in values[0] if isinstance(values[0][key], bool)}
            parity[head].update({key: timing_summary([row[key] for row in values]) for key in values[0] if key.startswith("max_")})
        result = {"status": "accepted", "scenes": len(records), "different_acquisition_sessions": len(selected),
                  "protocol_sha256": binding, "runtime": protocol["runtime"], "load_both_heads_s": load_s,
                  "fresh_vs_archived": parity, "single_rl_matches_dual_exact": sum(x["single_vs_dual_rl"]["native_exact"] for x in records),
                  "forced_archived_prefix_scenes": sum(x["forced_archived_prefix"] is not None for x in records),
                  "seconds": monotonic() - started, "preparation_s": timing_summary([x["preparation_s"] for x in records]),
                  "dual_inference_s": timing_summary([x["dual_timing"]["total_s"] for x in records]),
                  "single_rl_inference_s": timing_summary([x["single_rl_timing"]["total_s"] for x in records]),
                  "incremental_dual_s": timing_summary([x["dual_timing"]["total_s"] - x["single_rl_timing"]["total_s"] for x in records]),
                  "dual_prefix_s": timing_summary([x["dual_timing"]["prefix_s"] for x in records]),
                  "dual_action_s": {head: timing_summary([x["dual_timing"]["actions_s"][head] for x in records]) for head in HEADS}}
        atomic_bytes(output / "acceptance.json", encode(result))
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
