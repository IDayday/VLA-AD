"""Evaluate one same-teacher, DESIGN-nominated single-trajectory comparator."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

import torch

from full_eval import (EXPECTED, POINTS, POINT_SEEDS, RESULTS, TASK, commands, external_observation,
                       load_head, published_grid, read, sha, trained, verify_lock)
from train import json_file


HERE = Path(__file__).resolve()
OUTPUT = RESULTS.parent / "point-external-followup-v1"
FREEZE = OUTPUT / "freeze.json"
CONTRACT = TASK / "research/edge-world-point-external-followup.md"
ENV = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
       "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}


def selection():
    reference = verify_lock()
    bone = reference["nomination"]["bone"]
    panel = RESULTS / "design" / bone / "complete.json"
    design = read(panel)
    if ((design["status"], design["role"], design["scenes"], design["recordings"])
            != ("FULL_WORLD4S_NATIVE_PANEL_COMPLETE", "design", 6843, 22)):
        raise ValueError("Point comparator requires the original full DESIGN")
    means = {}
    for method in POINTS:
        by_protocol = [design["protocols"][version]["scores"][method]["seed_points"] for version in ("v1", "v2")]
        if any(set(map(int, rows)) != set(POINT_SEEDS) for rows in by_protocol):
            raise ValueError("Point comparison must retain the full fixed training seed set")
        means[method] = sum(sum(rows.values()) for rows in by_protocol) / (2 * len(POINT_SEEDS))
    method = max(POINTS, key=means.__getitem__)
    grid = published_grid(bone)
    weights = {}
    for seed in POINT_SEEDS:
        path = trained(bone, method, seed) / "weights.pt"
        weights[str(seed)] = grid[(method, seed)]
        if sha(path) != weights[str(seed)]:
            raise ValueError(f"Point weights changed for seed {seed}")
    return {"status": "SAME_TEACHER_POINT_FOLLOWUP_FROZEN", "scope": "post_world_external_followup",
            "bone": bone, "method": method, "design_means": means, "weights_by_seed": weights,
            "contract_sha256": sha(CONTRACT), "world_freeze_sha256": sha(RESULTS / "confirmation-lock.json"),
            "design_sha256": sha(panel), "world_navhard_sha256": sha(RESULTS / "NAVHARD" / bone / "complete.json")}


def verify_selection():
    proof = read(FREEZE)
    if proof != selection():
        raise ValueError("Point comparator nomination or source changed")
    return proof


def export(split, seed):
    proof = verify_selection()
    method, bone = proof["method"], proof["bone"]
    mapper, past, binding = external_observation(bone, split)
    name = f"{method}-{seed}"
    output = OUTPUT / split / "exports" / name
    path, receipt = output / "official.json", output / "complete.json"
    digest = proof["weights_by_seed"][str(seed)]
    if receipt.exists():
        existing = read(receipt)
        if (existing["weights_sha256"], existing["binding_sha256"], existing["predictions_sha256"]) != (digest, binding, sha(path)):
            raise ValueError(f"Point comparator export changed for seed {seed}")
        return existing
    torch.set_num_threads(2)
    model = load_head(method, trained(bone, method, seed) / "weights.pt", digest)
    poses = commands(model, method, mapper, past)
    json_file(path, dict(zip(mapper.tokens.tolist(), poses.tolist(), strict=True)))
    result = {"status": "FROZEN_POINT_PROPOSAL_EXPORTED", "rows": len(poses), "seed": seed,
              "binding_sha256": binding, "weights_sha256": digest, "predictions_sha256": sha(path)}
    json_file(receipt, result)
    return result


def benchmark(split):
    proof = verify_selection()
    root = OUTPUT / split
    root.mkdir(parents=True, exist_ok=True)

    def run(seed):
        name = f'{proof["method"]}-{seed}'
        output = root / "exports" / name
        output.mkdir(parents=True, exist_ok=True)
        with (output / "export.log").open("a") as logs:
            subprocess.run([sys.executable, "-B", str(HERE), "export", split, "--seed", str(seed)],
                           cwd=TASK, env=ENV, stdout=logs, stderr=subprocess.STDOUT, check=True)
        receipt = read(output / "complete.json")
        path = output / "official.json"
        if receipt["rows"] != EXPECTED[split] or receipt["predictions_sha256"] != sha(path):
            raise ValueError(f"Point comparator lost coverage for {name}")
        return name, path

    cpus = len(os.sched_getaffinity(0))
    with ThreadPoolExecutor(max(1, min(len(POINT_SEEDS), cpus // 2))) as lanes:
        submissions = dict(lanes.map(run, POINT_SEEDS))
    protocols = ("v1", "v2") if split == "TEST" else ("navhard",)
    fields = [arg for name, path in submissions.items() for arg in ("--predictions", f"{name}={path}")]
    summary = {}
    for protocol in protocols:
        out = root / protocol
        score_receipt = out / "complete.json"
        if not score_receipt.exists():
            if out.exists():
                out.rename(root / f"{protocol}-partial-{uuid4().hex}")
            with (root / f"{protocol}.log").open("a") as logs:
                subprocess.run([sys.executable, "-B", str(TASK / "src/score_policies.py"), "--protocol", protocol,
                                "--split", split, "--workers", str(cpus), "--output", str(out), *fields], cwd=TASK,
                               env=ENV, stdout=logs, stderr=subprocess.STDOUT, check=True)
        score = read(score_receipt)
        if ((score["status"], score["split"], score["protocol"], score["scenes"], score["full_split_covered"])
                != ("complete", split, protocol, EXPECTED[split], True) or set(score["models"]) != set(submissions)
                or (split == "NAVHARD" and score["groups"] != 225)
                or any(score["predictions"][name]["sha256"] != sha(path) for name, path in submissions.items())):
            raise ValueError(f"Missing native point comparator results for {split}/{protocol}")
        summary[protocol] = {"receipt_sha256": sha(score_receipt), "models": score["models"]}
    result = {"status": "POINT_ONLY_FROZEN_EXTERNAL_COMPLETE", "split": split, "rows": EXPECTED[split],
              "freeze_sha256": sha(FREEZE), "protocols": summary}
    json_file(root / "complete.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "export", "benchmark"))
    parser.add_argument("split", choices=EXPECTED, nargs="?")
    parser.add_argument("--seed", type=int, choices=POINT_SEEDS)
    args = parser.parse_args()
    if args.phase == "freeze":
        result = verify_selection() if FREEZE.exists() else selection()
        if not FREEZE.exists():
            OUTPUT.mkdir(parents=True, exist_ok=True)
            json_file(FREEZE, result)
    elif args.phase == "export":
        result = export(args.split, args.seed)
    else:
        result = benchmark(args.split)
    print(json.dumps(result, sort_keys=True), flush=True)
