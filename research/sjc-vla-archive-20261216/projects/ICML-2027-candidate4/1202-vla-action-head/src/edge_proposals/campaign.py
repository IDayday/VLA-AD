"""Run the registered proposal-distillation matrix and native recording-level comparisons."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import socket
import subprocess
import sys
from uuid import uuid4

import numpy as np
import torch

from data import METHODS, ROOT, SEEDS, TASK, bind, observations, read, sha, write
from train import CONTRACT, emit_model, load_model

HERE = Path(__file__).resolve().parent
GRID = ROOT / "pilot-grid"
EVAL = ROOT / "pilot-evaluation"
BONES = ("release", "sft-g2")
ARMS = [(bone, method, seed) for bone in BONES for method in METHODS for seed in SEEDS]
ROSTER = TASK / "runtime/edge-priority-panel"


def fit_grid():
    host = socket.gethostname()
    if host != "dlc1y655hnd6ohva-master-0" or os.environ.get("COMPUTE_POOL_NODE") != host or torch.cuda.device_count() != 16:
        raise ValueError("Formal proposal training requires the allocated G2 16-device pod")
    labels = read(ROOT / "fit-labels/labels.json")
    if labels["smoke"] or labels["rows"] != 5120 or sha(ROOT / "fit-labels/supervision.npz") != labels["labels_sha256"]:
        raise ValueError("Incomplete true teacher and native supervision")
    physical = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if len(set(physical)) != 16:
        raise ValueError("Missing node-level 16-device allocation")
    def launch(experiment):
        lane, (bone, method, seed) = experiment
        output = GRID / bone / f"{method}-{seed}"
        output.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=physical[lane], PYTHONDONTWRITEBYTECODE="1",
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        with (output / "train.log").open("a") as log:
            subprocess.run([sys.executable, "-u", "-B", str(HERE / "train.py"), "--bone", bone, "--method", method,
                            "--seed", str(seed)], env=env, check=True, stdout=log, stderr=subprocess.STDOUT)
        r = read(output / "complete.json")
        if r["steps"] != 960 or r["labels_sha256"] != labels["labels_sha256"] or r["weights_sha256"] != sha(output / "weights.pt"):
            raise ValueError(f"Incomplete proposal training {output}")
        return (bone + "/" + method + "-" + str(seed), r["weights_sha256"])
    with ThreadPoolExecutor(max_workers=16) as pool:
        finished = dict(pool.map(launch, enumerate(ARMS)))
    write(GRID / "complete.json", {"status": "PROPOSAL_GRID16_COMPLETE", "host": host, "weights": finished, "contract": sha(CONTRACT)})


def emit(role):
    folder = EVAL / role
    folder.mkdir(exist_ok=True, parents=True)
    proof = read(GRID / "complete.json")
    if len(proof["weights"]) != 16:
        raise ValueError("Cannot compare a partial proposal grid")
    if role == "confirm":
        lock = read(EVAL / "selection.json")
        if lock["grid_sha256"] != sha(GRID / "complete.json"):
            raise ValueError("Strong proposal confirmation requires independently frozen weights")
    tokens = read(ROSTER / f"{role}.json")
    results, names = [], []
    torch.set_num_threads(min(16, len(os.sched_getaffinity(0))))
    for bone in BONES:
        x = observations(bone, role, tokens, "cpu")
        for b, method, seed in ARMS:
            if b != bone:
                continue
            key = bone + "/" + method + "-" + str(seed)
            model, receipt = load_model(GRID / key)
            if receipt["weights_sha256"] != proof["weights"][key]:
                raise ValueError("Proposal model changed since the grid freeze")
            actions, _, _ = emit_model(model, method, x)
            for i, tag in enumerate(("v1", "v2")):
                results.append(actions[:, i])
                names.append(key.replace("/", ".") + "." + tag)
    path = folder / "commands.npz"
    np.savez(path, poses=np.stack(results, 1), candidate_ids=np.tile(names, (len(tokens), 1)), tokens=np.asarray(tokens))
    write(folder / "commands.json", {"rows": len(tokens), "models": names, "sha256": sha(path), "grid_sha256": sha(GRID / "complete.json")})


def score(role, version, workers):
    folder = EVAL / role
    source = folder / "commands.npz"
    if sha(source) != read(folder / "commands.json")["sha256"]:
        raise ValueError("Changed proposal student inference")
    target = folder / version
    if (target / "complete.json").is_file():
        return
    staging = folder / (version + "-" + uuid4().hex)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    subprocess.run([sys.executable, "-B", str(TASK / "src/score_candidates.py"), "--protocol", version,
                    "--split", "TRAIN", "--input", str(source), "--output", str(staging), "--workers", str(workers),
                    "--batch-size", "64", "--verify-per-scene", "2"], env=env, check=True)
    staging.rename(target)


def report(role):
    folder = EVAL / role
    proof = read(folder / "commands.json")
    values = {}
    for v, metric in (("v1", "score"), ("v2", "score_no_ec")):
        native = folder / v
        rec = read(native / "complete.json")
        if rec["input_sha256"] != proof["sha256"] or rec["scenes"] != 1536 or sha(native / "metrics.npy") != rec["files_sha256"]["metrics.npy"]:
            raise ValueError("Partial or mismatched native student scores")
        ids = np.load(native / "candidate_ids.npy")
        if not np.array_equal(ids, np.tile(proof["models"], (len(ids), 1))):
            raise ValueError("Student action ordering changed")
        raw = np.load(native / "metrics.npy", mmap_mode="r")[:, :, rec["metric_names"].index(metric)] * 100
        values[v] = {k: raw[:, j] for j, k in enumerate(proof["models"])}
    tokens = np.load(folder / "v1/tokens.npy")
    if not np.array_equal(tokens, np.load(folder / "v2/tokens.npy")):
        raise ValueError("Different scoring cohorts across native protocols")
    sys.path.insert(0, str(TASK / "src/edge_teacher"))
    from features import read_metadata
    groups, ix, counts = np.unique(read_metadata("TRAIN", tokens, ["session"])["session"], return_inverse=True, return_counts=True)
    draws = np.random.default_rng(271015).integers(0, len(groups), (10000, len(groups)))
    tables = {}
    nominated = {}
    for bone in BONES:
        table = {}
        for method in METHODS:
            scores = {}
            for version in ("v1", "v2"):
                vectors = [values[version][f"{bone}.{method}-{seed}.{version}"] for seed in SEEDS]
                baseline = np.mean([values[version][f"{bone}.single-world-{seed}.{version}"] for seed in SEEDS], axis=0)
                delta = np.mean(vectors, axis=0) - baseline
                total = np.bincount(ix, weights=delta, minlength=len(groups))
                ci = np.quantile(total[draws].sum(1) / counts[draws].sum(1), [.025, .975])
                scores[version] = {"mean_pp": float(np.mean(vectors)), "by_seed": [float(s.mean()) for s in vectors],
                                   "minus_single_pp": float(delta.mean()), "recording_ci95": ci.tolist()}
            table[method] = scores
        tables[bone] = table
        if role == "design":
            nominated[bone] = max(METHODS, key=lambda m: (sum(table[m][v]["mean_pp"] for v in ("v1", "v2")) / 2, -METHODS.index(m)))
    write(folder / "summary.json", {"role": role, "rows": len(tokens), "recordings": len(groups), "by_bone": tables,
          "native_sha256": {v: sha(folder / v / "complete.json") for v in ("v1", "v2")}})
    if role == "design":
        write(EVAL / "selection.json", {"status": "FROZEN_BEFORE_CONFIRM", "nominated": nominated,
              "design_sha256": sha(folder / "summary.json"), "grid_sha256": sha(GRID / "complete.json"), "contract": sha(CONTRACT)})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["bind", "grid", "emit", "v1", "v2", "report"])
    p.add_argument("--role", choices=["design", "confirm"], default="design")
    p.add_argument("--workers", type=int, default=34)
    a = p.parse_args()
    if a.action == "bind":
        bind(False)
    elif a.action == "grid":
        fit_grid()
    elif a.action == "emit":
        emit(a.role)
    elif a.action == "report":
        report(a.role)
    else:
        score(a.role, a.action, a.workers)


if __name__ == "__main__":
    main()
