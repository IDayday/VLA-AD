"""A common 256-observation Qwen P1/P2 gate and paired acceptance."""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from time import monotonic
import uuid

import numpy as np
import torch

from features_data import TASK, read_json
from features_pack import sha
from qwen_backbone import binding, runtime_path
from qwen_backbone_pack import (
    COUNTS, FORMAT, SOURCE, SOURCE_FILES, accept, environment, input_rows, load, source_rows, write_json,
)


ROWS = 256
BLOCK = 4
LOGS = 32
SEED = 270839
MODES = ("p1", "p2")


def prepare(args):
    root = runtime_path(args.root)
    if root.exists():
        raise FileExistsError(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    dsw = runtime_path(args.dsw) / "TRAIN"
    gate = read_json(dsw / "plan.json")
    gate_keys = []
    for item in gate["chunks"]:
        if not accept(dsw, item, gate, sha(dsw / "plan.json"), checksums=True):
            raise ValueError("No accepted DSW reference chunk")
        gate_keys.extend(row["token"] for row in input_rows(dsw, item))
    required = set(gate_keys)
    rng = np.random.default_rng(SEED)
    logs = defaultdict(list)
    pinned = defaultdict(list)
    for rows in source_rows("TRAIN"):
        for case in rows:
            logs[case["raw_path"]].append(case)
            if case["token"] in required:
                pinned[case["raw_path"]].append(case)
    if sum(map(len, pinned.values())) != len(required):
        raise ValueError("DSW tokens do not match the production source plan")
    eligible = sorted(path for path, rows in logs.items() if len(rows) >= 8 and path not in pinned)
    chosen_logs = sorted([*pinned, *rng.choice(eligible, LOGS - len(pinned), replace=False).tolist()])
    selected = []
    for path in chosen_logs:
        must = pinned[path]
        other = [case for case in logs[path] if case["token"] not in required]
        picked = rng.choice(len(other), min(len(other), max(0, 8 - len(must))), replace=False)
        selected.extend([*must, *(other[i] for i in picked)])
    selected_tokens = {row["token"] for row in selected}
    leftovers = [case for path in chosen_logs for case in logs[path] if case["token"] not in selected_tokens]
    if len(selected) < ROWS:
        selected.extend(leftovers[i] for i in rng.choice(len(leftovers), ROWS - len(selected), replace=False))
    selected.sort(key=lambda row: (row["raw_path"], row["frame_index"]))
    if (len(selected) != ROWS or len({row["token"] for row in selected}) != ROWS
            or len({row["raw_path"] for row in selected}) != LOGS or not required <= {row["token"] for row in selected}):
        raise ValueError("Incomplete real 256-observation reference panel")
    tmp = root.with_name(f".{root.name}-{uuid.uuid4().hex}")
    tmp.mkdir()
    try:
        shared = tmp / "shared" / "TRAIN"
        shared.mkdir(parents=True)
        chunks = []
        for i, offset in enumerate(range(0, ROWS, BLOCK)):
            rows = selected[offset:offset + BLOCK]
            name = f"chunk{i:05d}"
            path = shared / f"{name}.json"
            write_json(path, rows)
            chunks.append({"name": name, "count": len(rows), "sha256": sha(path)})
        info = binding(verify_weights=True)
        plan = {"format": FORMAT, "split": "TRAIN", "tokens": 64, "width": info["observed_width_from_config"],
                "dtype": "bfloat16", "supervised": False, "full_count": COUNTS["TRAIN"], "count": ROWS,
                "engineering": True, "source_full_key_lengths": dict(Counter({16: COUNTS["TRAIN"]})),
                "chunks": chunks, "source_plan": {"path": str(SOURCE / "TRAIN/plan.json"),
                                                "sha256": sha(SOURCE / "TRAIN/plan.json")},
                "source_code": {name: sha(TASK / "src" / name) for name in SOURCE_FILES}, "backbone": info,
                "environment": environment()}
        write_json(shared / "plan.json", plan)
        for mode in MODES:
            new = tmp / mode / "TRAIN"
            new.mkdir(parents=True)
            for f in shared.iterdir():
                os.link(f, new / f.name)
        write_json(tmp / "manifest.json", {"status": "frozen", "rows": ROWS, "blocks": len(chunks), "logs": LOGS,
                   "selection_seed": SEED, "shared_plan_sha256": sha(shared / "plan.json"),
                   "core_pack_sha256": plan["source_code"]["qwen_backbone_pack.py"],
                   "dsw_root": str(dsw.parent), "dsw_plan_sha256": sha(dsw / "plan.json"), "dsw_tokens": gate_keys})
        tmp.rename(root)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
    print(json.dumps(read_json(root / "manifest.json"), indent=2), flush=True)


def proof_inputs(root, mode):
    manifest = read_json(root / "manifest.json")
    expected = manifest["shared_plan_sha256"]
    for view in ("shared", mode):
        if sha(root / view / "TRAIN/plan.json") != expected:
            raise ValueError("Plan differs from the frozen common panel")
    return manifest, read_json(root / mode / "TRAIN/plan.json")


def validate_ranks(root, mode, receipt, plan, manifest):
    directory = root / mode
    logroot = Path(receipt["launch_log_root"])
    processes = int(mode[1:])
    ranks = 16 * processes
    warm_time = []
    peak_by_card = defaultdict(float)
    rank_counts = []
    seen = set()
    for rank in range(ranks):
        path = logroot / f"rank-{rank:03d}.log"
        processed = re.findall(r"^TRAIN (chunk\d+) (\d+) [0-9.]+$", path.read_text(), flags=re.MULTILINE)
        expected = plan["chunks"][rank::ranks]
        if [(item["name"], str(item["count"])) for item in expected] != processed or not processed:
            raise ValueError(f"Rank {rank} did not process its actual assigned observations")
        durations, memory = [], []
        for item in expected:
            band = accept(directory / "TRAIN", item, plan, manifest["shared_plan_sha256"], checksums=True)
            if not band or band["device"] != "PPU-ZW810E" or item["name"] in seen:
                raise ValueError("Absent, duplicate, or unexpected device's actual committed block")
            seen.add(item["name"])
            durations.extend(band["seconds_per_case"])
            memory.append(band["peak_reserved_gib"])
        card = receipt["devices"][rank % 16]
        rank_counts.append({"rank": rank, "allocation": card, "real_observations": len(durations),
                            "warm_observations": len(durations) - 1, "peak_reserved_gib": max(memory)})
        peak_by_card[card] += max(memory)
        warm_time.extend(durations[1:])
    if len(seen) != len(plan["chunks"]) or len({r["allocation"] for r in rank_counts}) != 16:
        raise ValueError("Missing true work on an allocated PPU")
    return {"rank_work": rank_counts, "active_cards": len(peak_by_card),
            "peak_worker_reserved_gib": max(r["peak_reserved_gib"] for r in rank_counts),
            "peak_sum_of_worker_reservations_per_card_gib": max(peak_by_card.values()),
            "worker_warm_samples_per_second": len(warm_time) / sum(warm_time)}


def run(args):
    root = runtime_path(args.root)
    manifest, plan = proof_inputs(root, args.arm)
    arm = root / args.arm
    if (arm / "benchmark.json").exists() or any(arm.glob("launch-*")):
        raise FileExistsError("Timed gate requires a fresh arm root")
    roster = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = roster.split(",") if roster is not None else list(map(str, range(torch.cuda.device_count())))
    if len(devices) != 16 or len(set(devices)) != 16:
        raise ValueError("Expected 16 physical PPU slots")
    count = int(args.arm[1:])
    command = [sys.executable, "-u", "-B", str(TASK / "src/qwen_backbone_pack.py"), "launch",
               "--root", str(arm), "--split", "TRAIN", "--gpus", "16", "--processes", str(count)]
    start = monotonic()
    subprocess.run(command, check=True)
    elapsed = monotonic() - start
    logroot, = arm.glob("launch-*")
    report = {**manifest, "status": "complete", "arm": args.arm, "processes_per_device": count, "devices": devices,
              "rows": ROWS, "seconds_end_to_end_including_source_verify": elapsed, "whole_node_samples_per_second": ROWS / elapsed,
              "core_launch_receipt": read_json(logroot / "complete.json"), "launch_log_root": str(logroot),
              "throughput_source_sha256": sha(Path(__file__))}
    report.update(validate_ranks(root, args.arm, report, plan, manifest))
    write_json(arm / "benchmark.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "rank_work"}, indent=2), flush=True)


def numeric(state, observed, reference):
    if observed.shape != reference.shape or observed.dtype != np.uint16 or reference.dtype != np.uint16:
        raise ValueError("Unexpected BF16 storage in committed observations")
    unequal = observed != reference
    state["values"] += observed.size
    state["bit_differences"] += int(unequal.sum())
    if unequal.any():
        convert = lambda u: (u.astype(np.uint32) << 16).view(np.float32)
        delta = convert(observed[unequal]) - convert(reference[unequal])
        if not np.isfinite(delta).all():
            raise ValueError("Nonfinite output mismatch")
        state["sum_squares"] += float((delta.astype(float) ** 2).sum())
        state["max_abs"] = max(state["max_abs"], float(np.abs(delta).max()))


def compare(args):
    root = runtime_path(args.root)
    manifest, plan = proof_inputs(root, MODES[0])
    evidence = {}
    for arm in MODES:
        proof_inputs(root, arm)
        row = read_json(root / arm / "benchmark.json")
        if (row["status"] != "complete" or row["shared_plan_sha256"] != manifest["shared_plan_sha256"]
                or row["rows"] != ROWS or row["throughput_source_sha256"] != sha(Path(__file__))):
            raise ValueError("PPU benchmark receipt does not belong to the same panel")
        audit = validate_ranks(root, arm, row, plan, manifest)
        if any(row[key] != value for key, value in audit.items()):
            raise ValueError("Published physical device receipt changed")
        evidence[arm] = row
    dsw_refs = {}
    dsw = Path(manifest["dsw_root"]) / "TRAIN"
    if sha(dsw / "plan.json") != manifest["dsw_plan_sha256"]:
        raise ValueError("DSW observation plan changed")
    dsw_plan = read_json(dsw / "plan.json")
    for item in dsw_plan["chunks"]:
        if not accept(dsw, item, dsw_plan, manifest["dsw_plan_sha256"], checksums=True):
            raise ValueError("Incomplete DSW reference outputs")
        source = dsw / item["name"]
        for i, token in enumerate(load(source / "token.npy").tolist()):
            dsw_refs[token] = {k: load(source / f"{k}.npy")[i] for k in ("z", "aux", "mask", "index")}
    acc = {label: dict(values=0, bit_differences=0, sum_squares=0., max_abs=0.)
           for label in ("p2-p1", "p1-dsw", "p2-dsw")}
    visited = set()
    for item in plan["chunks"]:
        a, b = (root / mode / "TRAIN" / item["name"] for mode in MODES)
        d1, d2 = ({key: load(folder / f"{key}.npy") for key in ("token", "index", "mask", "aux", "z", "source_grid")}
                  for folder in (a, b))
        for key in ("token", "index", "mask", "aux", "source_grid"):
            if not np.array_equal(d1[key], d2[key]):
                raise ValueError(f"PPU arms differ in causal state, key or input layout {key}")
        keys = [row["token"] for row in input_rows(root / MODES[0] / "TRAIN", item)]
        if d1["token"].tolist() != keys or set(keys) & visited:
            raise ValueError("Complete output keys differ from the common panel")
        visited.update(keys)
        numeric(acc["p2-p1"], d2["z"], d1["z"])
        for i, token in enumerate(keys):
            if token not in dsw_refs:
                continue
            reference = dsw_refs[token]
            for mode, values in zip(MODES, (d1, d2), strict=True):
                if any(not np.array_equal(values[k][i], reference[k]) for k in ("mask", "aux", "index")):
                    raise ValueError("Shared DSW scene has a different key or auxiliary state")
                numeric(acc[f"{mode}-dsw"], values["z"][i], reference["z"])
    if len(visited) != ROWS or not set(manifest["dsw_tokens"]) <= visited:
        raise ValueError("PPU reference key coverage differs")
    comparison = {}
    for key, stats in acc.items():
        comparison[key] = {"bf16_values": stats["values"], "bit_differences": stats["bit_differences"],
                           "max_abs": stats["max_abs"], "rms": (stats["sum_squares"] / stats["values"])**.5}
    parity = all(report["bit_differences"] == 0 for report in comparison.values())
    speed = {mode: evidence[mode]["seconds_end_to_end_including_source_verify"] for mode in MODES}
    selected = min(speed, key=speed.get) if parity else None
    if selected == "p2" and speed["p2"] > .97 * speed["p1"]:
        selected = "p1"
    out = {"status": "pass" if parity else "numeric_mismatch_hold", "manifest": manifest,
           "measurement": evidence, "same_keys_mask_aux_grid": True, "bf16_numeric": comparison,
           "best": {"arm": selected, "processes_per_device": int(selected[1:])} if selected else None,
           "selection_rule": "Require bitwise parity; choose fastest end-to-end, with P1 preferred within 3 percent."}
    write_json(root / "comparison.json", out)
    print(json.dumps({k: v for k, v in out.items() if k != "measurement"}, indent=2), flush=True)
    if not parity:
        raise ValueError("The measured numeric differences were saved; no automatic concurrency selection")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--dsw", type=Path, default=TASK / "runtime/qwen_backbone_dsw")
    run_parser = sub.add_parser("run")
    run_parser.add_argument("--arm", choices=MODES, required=True)
    comp = sub.add_parser("compare")
    for command in (prep, run_parser, comp):
        command.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    {"prepare": prepare, "run": run, "compare": compare}[args.command](args)


if __name__ == "__main__":
    main()
