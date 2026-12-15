"""Compare the two sixteen-device smoke packs on identical real scenes."""
import argparse
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch

from features_data import PackedVLA, TASK, read_json
from features_pack import plan_jobs, receipt_ok


def rows(root, split):
    dataset = PackedVLA(root, split)
    result = {sample["token"]: sample for sample in dataset}
    if len(result) != len(dataset):
        raise ValueError(f"Duplicate token in {root}/{split}")
    return result


def differences(a, b):
    fields = ["index", "mask", "aux"] + (["gt"] if "gt" in a else [])
    if a.keys() != b.keys() or any(not torch.equal(torch.as_tensor(a[key]), torch.as_tensor(b[key])) for key in fields):
        raise ValueError(f"Identity, mask or target mismatch at {a['token']}")
    delta = a["z"] - b["z"]
    return float(delta.abs().max()), float(delta.square().mean().sqrt())


def timing(root, processes):
    jobs = plan_jobs(root, ("TRAIN", "TUNE"), tune_every=4)
    world = 16 * processes
    ranks = defaultdict(list)
    runtimes = set()
    for offset, (path, item, _) in enumerate(jobs):
        folder = path / item["name"]
        if not receipt_ok(folder, item):
            raise ValueError(f"Incomplete pack {folder}")
        entry = read_json(folder / "complete.json")
        if entry["count"] != len(entry["per_sample_seconds"]):
            raise ValueError(f"Invalid timing receipt in {folder}")
        runtimes.add((entry["torch"], entry["transformers"], entry["device"]))
        ranks[offset % world].append(entry)
    if len(ranks) != world or len(runtimes) != 1:
        raise ValueError(f"Incomplete rank coverage or mixed runtimes in {root}")
    warm = [
        seconds
        for rank in range(world)
        for seconds in [t for chunk in ranks[rank] for t in chunk["per_sample_seconds"]][1:]
    ]
    by_device = defaultdict(list)
    for rank in range(world):
        by_device[rank % 16].extend(ranks[rank])
    gpus = []
    for rank, entries in sorted(by_device.items()):
        ends = [datetime.fromisoformat(entry["created"]).timestamp() for entry in entries]
        starts = [end - entry["seconds"] for end, entry in zip(ends, entries)]
        span = max(ends) - min(starts)
        gpus.append({"device_position": rank, "scenes": sum(entry["count"] for entry in entries), "span_s": span,
                     "scenes_per_second": sum(entry["count"] for entry in entries) / span})
    return {
        "workers": world, "samples": len(warm) + world,
        "warm_median_seconds_per_worker_sample": median(warm),
        "warm_worst_seconds_per_worker_sample": max(warm),
        "peak_reserved_gib_per_worker": max(entry["peak_reserved_gib"] for entries in ranks.values() for entry in entries),
        "pack_span_throughput_scenes_per_s_per_gpu_median": median(x["scenes_per_second"] for x in gpus),
        "per_device": gpus, "torch_transformers_device": list(next(iter(runtimes))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p1", type=Path, required=True)
    parser.add_argument("--p2", type=Path, required=True)
    parser.add_argument("--dsw", type=Path, default=TASK / "runtime/features_smoke")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    comparison = {}
    for split in ("TRAIN", "TUNE"):
        a, b = rows(args.p1, split), rows(args.p2, split)
        if a.keys() != b.keys():
            raise ValueError(f"Smoke cohorts differ for {split}")
        errors = [differences(a[token], b[token]) for token in a]
        dsw = rows(args.dsw, split)
        shared = sorted(a.keys() & dsw.keys())
        dsw_errors = {}
        for token in shared:
            max_abs, rms = differences(a[token], dsw[token])
            dsw_errors[token] = {"max_abs": max_abs, "rms": rms}
        comparison[split] = {
            "scenes": len(a), "p1_vs_p2_max_abs": max(error[0] for error in errors),
            "p1_vs_p2_max_sample_rms": max(error[1] for error in errors),
            "dsw_shared_tokens": dsw_errors,
        }
    receipt = {
        "comparison": comparison, "p1": timing(args.p1, 1), "p2": timing(args.p2, 2),
        "dsw_reference": "INITIAL_DSW_PPU_TORCH2_11_TRANSFORMERS5_12_MODEL_BUFFER_CAST_BF16",
        "dsw_current_forward_reference": str(TASK / "records/features_dsw_parity.json"),
    }
    args.output = args.output.resolve()
    if args.output.parent != TASK / "records" or not args.output.name.startswith("features"):
        raise ValueError("Use the assigned records/features* path")
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
