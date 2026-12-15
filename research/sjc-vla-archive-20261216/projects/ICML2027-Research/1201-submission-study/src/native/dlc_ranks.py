"""Persistent per-device native Qwen workers for a public-pool 16-card allocation."""

import argparse
from collections import Counter
import os
from pathlib import Path
import subprocess
from typing import Literal

from archive_audit import ROOT, fingerprint, read_json, sha256, write_json


HERE = Path(__file__).resolve().parent
RUNNER = HERE / "run_qwen.sh"


def receipt_totals(output, stage, world_size, expected_tokens):
    rank_files = [(output / f"infer-rank-{r:02d}.json" if stage == "infer"
                   else output / f"rank-{r:02d}.json") for r in range(world_size)]
    tokens = Counter()
    expected = set(expected_tokens)
    for rank_receipt in rank_files:
        d = read_json(rank_receipt)
        rows = d["cases"] if stage == "infer" else d["receipts"]
        for token, digest in rows.items():
            path = output / ("infer" if stage == "infer" else "rows") / f"{token}.json"
            if token not in expected or sha256(path) != digest:
                raise ValueError(f"Wrong rank member or changed artifact {path}")
            tokens[token] += 1
    if set(tokens) != expected or set(tokens.values()) != {1}:
        raise ValueError(f"Missing or duplicate anchor receipts {len(tokens)}/{len(expected)}")
    return {str(path): sha256(path) for path in rank_files}


def launch(stage: Literal["infer", "score"], manifest, output, world_size, inference):
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if stage == "infer" else [""] * world_size
    if stage == "infer" and (len(devices) != world_size or "" in devices or len(set(devices)) != world_size):
        raise ValueError(f"Expected {world_size} different pool-visible devices")
    source = read_json(manifest)
    tokens = [case["token"] for case in source["cases"]]
    if len(set(tokens)) != len(tokens) or len(tokens) < world_size:
        raise ValueError("Duplicate anchors or too few anchors for requested ranks")
    if stage == "score" and source["role"] == "locked":
        lock = output.parent / "policy-selection-lock.json"
        if not lock.is_file() or read_json(lock)["manifest_sha256"] != sha256(manifest):
            raise ValueError(f"Sealed evaluation requires its frozen policy-selection receipt {lock}")
    if stage == "score" and inference is None:
        raise ValueError("Scoring requires --inference")
    output.mkdir(parents=True, exist_ok=True)
    logs = ROOT / "logs/native" / output.resolve().relative_to(ROOT / "results/native")
    logs.mkdir(parents=True, exist_ok=True)
    jobs = []
    failed = {}
    try:
        for rank, device in enumerate(devices):
            script = HERE / ("infer_qwen.py" if stage == "infer" else "score_qwen.py")
            protocol = (["infer", str(manifest), str(output)] if stage == "infer"
                        else [str(manifest), str(inference), str(output)])
            command = ["/bin/bash", str(RUNNER), str(script), *protocol, "--rank", str(rank),
                       "--world-size", str(world_size)]
            with (logs / f"{stage}-rank-{rank:02d}.log").open("ab") as stream:
                task = subprocess.Popen(command, env={**os.environ, "CUDA_VISIBLE_DEVICES": device},
                                        stdout=stream, stderr=subprocess.STDOUT)
            jobs.append(task)
        for rank, task in enumerate(jobs):
            status = task.wait()
            if status:
                failed[rank] = status
    except BaseException:
        for task in jobs:
            if task.poll() is None:
                task.terminate()
        for task in jobs:
            task.wait()
        raise
    if failed:
        raise RuntimeError(f"Nonzero native rank exit: {failed}")
    receipts = receipt_totals(output, stage, world_size, tokens)
    write_json(output / "ACCEPTED.json", {"stage": stage, "devices": devices, "world_size": world_size,
                                        "rows": len(tokens), "manifest": fingerprint(manifest), "per_rank": receipts})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("infer", "score"))
    cli.add_argument("manifest", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--world-size", type=int, default=16)
    cli.add_argument("--inference", type=Path)
    args = cli.parse_args()
    if (ROOT / "results/native") not in args.output.resolve().parents:
        cli.error("Choose an output directory inside results/native")
    launch(args.stage, args.manifest, args.output, args.world_size, args.inference)
