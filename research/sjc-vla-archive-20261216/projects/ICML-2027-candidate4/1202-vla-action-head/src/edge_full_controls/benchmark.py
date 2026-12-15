"""Export and score locked full-A controllers on NAVTEST or full two-stage NavHard."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

import numpy as np
import torch

from evaluate import grid_receipt, locked, runnable_export
from features import MappedFeatures
from fit import ARMS
from source import BACKBONES, OUT, TASK, load, read, sha

from train import atomic_file, json_file


EXPECTED = {"TEST": 12146, "NAVHARD": 5912}


def output_folder(bone, split):
    return OUT / "benchmark-v1" / split / bone


def source_corpus(split):
    folder = "corpus-lossless" if split == "NAVHARD" else "corpus-raw"
    return TASK / "runtime" / folder / split


def bind_observations(bone, split, features, plan_path, *, verify_freeze=locked):
    verify_freeze()
    out = output_folder(bone, split)
    out.mkdir(parents=True, exist_ok=True)
    plan = read(plan_path)
    n = EXPECTED[split]
    variant = "sft-g2-e004" if bone == "sft-g2" else bone
    if (plan["split"], plan["count"], plan["feature_shape"], plan["checkpoint"]["variant"]) != (split, n, [132, 2048], variant):
        raise ValueError("Wrong Edge backbone or benchmark observation plan")
    plan_sha = sha(plan_path)
    raw = source_corpus(split)
    tokens = load(raw / "token.npy").astype(str)
    indices = load(raw / "index.npy")
    if len(set(tokens)) != n or len(set(indices.tolist())) != n:
        raise ValueError("Unexpected benchmark population")
    if split == "NAVHARD" and Counter(map(len, tokens)) != {16: 450, 17: 5462}:
        raise ValueError("NavHard full-width synthetic identities were not preserved")
    identity = {"features": str(features.resolve()), "plan": str(plan_path.resolve()), "plan_sha256": plan_sha,
                "past_aux_sha256": sha(raw / "aux.npy"), "token_sha256": sha(raw / "token.npy"),
                "index_sha256": sha(raw / "index.npy"), "bone": bone, "split": split, "rows": n}
    receipt = out / "input-binding.json"
    if receipt.exists():
        before = read(receipt)
        if before["identity"] != identity or before["positions_sha256"] != sha(out / "positions.npy"):
            raise ValueError("Existing frozen benchmark inputs changed")
        return before
    lookup = {token: i for i, token in enumerate(tokens)}
    positions = np.full((n, 2), -1, dtype=np.int32)
    for block_no, block in enumerate(plan["chunks"]):
        folder = features / block["name"]
        proof = read(folder / "complete.json")
        if ((proof["count"], proof["plan_sha256"], proof["rows_sha256"]) != (block["count"], plan_sha, block["sha256"])
                or any(sha(folder / (name + ".npy")) != proof["files"][name]
                       for name in ("z", "query", "token", "index"))):
            raise ValueError(f"Unverified benchmark feature block {folder}")
        found_tokens = load(folder / "token.npy").astype(str)
        found_indices = load(folder / "index.npy")
        for pos, token in enumerate(found_tokens):
            row = lookup[token]
            if positions[row, 0] >= 0 or found_indices[pos] != indices[row]:
                raise ValueError(f"Duplicate or misaligned benchmark token {token}")
            positions[row] = (block_no, pos)
    if np.any(positions < 0):
        raise ValueError("Incomplete frozen benchmark features")
    atomic_file(out / "positions.npy", lambda handle: np.save(handle, positions, allow_pickle=False))
    result = {"status": "FROZEN_BENCHMARK_OBSERVATION_COVERAGE_VERIFIED", "identity": identity,
              "positions_sha256": sha(out / "positions.npy")}
    json_file(receipt, result)
    return result


def export(bone, split, method, seed):
    locked()
    torch.set_num_threads(2)
    out = output_folder(bone, split)
    proof = read(out / "input-binding.json")
    identity = proof["identity"]
    raw = source_corpus(split)
    plan = Path(identity["plan"])
    if (identity["split"] != split or identity["bone"] != bone or sha(plan) != identity["plan_sha256"]
            or sha(raw / "aux.npy") != identity["past_aux_sha256"]
            or sha(raw / "token.npy") != identity["token_sha256"] or sha(raw / "index.npy") != identity["index_sha256"]
            or sha(out / "positions.npy") != proof["positions_sha256"]):
        raise ValueError("Changed benchmark observation payload")
    tokens, indices = load(raw / "token.npy").astype(str), load(raw / "index.npy")
    mapper = MappedFeatures(identity["features"], read(plan)["chunks"], load(out / "positions.npy"),
                            tokens, indices, identity["plan_sha256"])
    run = out / "exports" / f"{method}-{seed}"
    result = runnable_export(mapper, np.array(load(raw / "aux.npy"), copy=True), bone, method, seed, grid_receipt(bone),
                             run, {"benchmark_input_sha256": sha(out / "input-binding.json"), "split": split})
    poses = load(run / "plans.npy")
    payload = dict(zip(tokens.tolist(), poses.tolist(), strict=True))
    json_file(run / "official-predictions.json", payload)
    result["official_predictions_sha256"] = sha(run / "official-predictions.json")
    json_file(run / "official-complete.json", result)
    return result


def score(bone, split):
    freeze = locked()
    out = output_folder(bone, split)
    grid = grid_receipt(bone)
    cpus = len(os.sched_getaffinity(0))
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OPENBLAS_NUM_THREADS": "1",
                   "MKL_NUM_THREADS": "1", "OMP_NUM_THREADS": "2"}

    def run(arm):
        method, seed = arm
        name = f"{method}-{seed}"
        folder = out / "exports" / name
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "run.log").open("a") as log:
            command = [sys.executable, "-B", __file__, "export", bone, split, "--method", method, "--seed", str(seed)]
            subprocess.run(command, cwd=TASK, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)
        receipt = read(folder / "official-complete.json")
        path = folder / "official-predictions.json"
        if (receipt["rows"] != EXPECTED[split] or receipt["weights_sha256"] != grid["weights_sha256"][name]
                or receipt["official_predictions_sha256"] != sha(path)):
            raise ValueError(f"Unverified external commands for {name}")
        return name, path

    with ThreadPoolExecutor(max(1, min(len(ARMS), cpus // 2))) as lanes:
        official = dict(lanes.map(run, ARMS))
    protocols = ("navhard",) if split == "NAVHARD" else ("v1", "v2")
    summary = {}
    for protocol in protocols:
        folder = out / f"edge-full-{bone.lower()}-{split.lower()}-{protocol}"
        if not (folder / "complete.json").exists():
            if folder.exists():
                folder.rename(out / f"{protocol}-partial-{uuid4().hex}")
            model_args = [part for name, file in official.items() for part in ("--predictions", f"{name}={file}")]
            command = [sys.executable, "-B", str(TASK / "src/score_policies.py"), "--protocol", protocol,
                       "--split", split, "--workers", str(cpus), "--output", str(folder), *model_args]
            with (out / f"{protocol}.log").open("a") as log:
                subprocess.run(command, cwd=TASK, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)
        result = read(folder / "complete.json")
        if (result["status"] != "complete" or result["protocol"] != protocol or result["split"] != split
                or not result["full_split_covered"] or result["scenes"] != EXPECTED[split]
                or (split == "NAVHARD" and result["groups"] != 225)
                or set(result["models"]) != set(official)
                or any(result["predictions"][name]["sha256"] != sha(path) for name, path in official.items())):
            raise ValueError(f"Incomplete native benchmark result for {protocol}")
        summary[protocol] = {"models": result["models"], "native_receipt_sha256": sha(folder / "complete.json")}
    result = {"status": "FROZEN_EXTERNAL_NATIVE_BENCHMARK_COMPLETE", "bone": bone, "split": split,
              "nomination": freeze["main_nomination"], "protocols": summary, "rows": EXPECTED[split]}
    json_file(out / "complete.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("bind", "export", "score"))
    parser.add_argument("bone", choices=BACKBONES)
    parser.add_argument("split", choices=EXPECTED)
    parser.add_argument("--features", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--method")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.phase == "bind":
        if args.features is None or args.plan is None:
            parser.error("Bind needs the explicit completed feature split path and its plan.json")
        result = bind_observations(args.bone, args.split, args.features, args.plan)
    elif args.phase == "export":
        if (args.method, args.seed) not in ARMS:
            parser.error("Use one of the preregistered method and seed combinations")
        result = export(args.bone, args.split, args.method, args.seed)
    else:
        result = score(args.bone, args.split)
    print(json.dumps(result, sort_keys=True), flush=True)
