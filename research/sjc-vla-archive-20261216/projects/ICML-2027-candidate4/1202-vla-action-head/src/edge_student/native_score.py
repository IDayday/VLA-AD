"""Compare frozen Edge controls on the DESIGN or CONFIRM TRAIN panel."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

import numpy as np

from data import TASK, load, local_output, read, roster, sha
from model import METHODS
from train import SEEDS, atomic_file, json_file


PROTOCOLS = {"v1": "score", "v2": "score_no_ec"}
BOOTSTRAP_SEED, DRAWS = 270994, 10000


def combine(bundle, exports, output, confirmation):
    proof = read(bundle / "complete.json")
    role = proof["role"]
    if role not in ("design", "confirm") or proof["split"] != "TRAIN" or proof["smoke"]:
        raise ValueError("Score a full DESIGN or frozen CONFIRM project TRAIN panel")
    tokens, groups, digest = roster(role)
    sessions_file = bundle / "session.npy"
    if sha(sessions_file) != proof["files"][sessions_file.name]:
        raise ValueError("Panel recording identities changed")
    sessions = load(sessions_file).astype(str)
    if proof["roster_sha256"] != digest or set(sessions) != groups:
        raise ValueError("Scoring linkage and frozen panel membership differ")
    if role == "confirm":
        choice = read(confirmation) if confirmation else {}
        if choice.get("status") != "DESIGN_FROZEN_FOR_CONFIRMATION":
            raise ValueError("The DESIGN decision has not been frozen")
    plans = {}
    bundle_sha = sha(bundle / "complete.json")
    for export in exports:
        claim, file = read(export / "complete.json"), export / "plans.npz"
        arm = (claim["method"], claim["seed"])
        if (claim["status"] != "PLANS_READY_FOR_NATIVE_SCORING" or claim["role"] != role
                or claim["bundle_sha256"] != bundle_sha or claim["plans_sha256"] != sha(file)
                or arm in plans or arm[0] not in METHODS or arm[1] not in SEEDS):
            raise ValueError(f"Invalid or repeated export: {export}")
        if role == "confirm" and claim["weights_sha256"] not in choice["weights_sha256"]:
            raise ValueError(f"Unexpected weight in CONFIRM: {export}")
        with np.load(file, allow_pickle=False) as arrays:
            paths = arrays["poses"]
            if (arrays["tokens"].tolist() != tokens or paths.shape != (len(tokens), 8, 3)
                    or not np.isfinite(paths).all()):
                raise ValueError(f"Lost one-plan-per-token coverage in {export}")
            plans[arm] = paths
    arms = [(method, seed) for method in METHODS for seed in SEEDS if (method, seed) in plans]
    if role == "design" and len(arms) != len(METHODS) * len(SEEDS):
        raise ValueError("DESIGN needs all four controls and three preregistered seeds")
    if any(("bc", seed) not in plans for _, seed in arms):
        raise ValueError("Each arm must be paired with BC for the same seed")
    identifiers = np.asarray([f"{method}-{seed}" for method, seed in arms])
    path = output / "candidates.npz"
    arrays = {"tokens": tokens, "candidate_ids": np.tile(identifiers, (len(tokens), 1)),
              "poses": np.stack([plans[arm] for arm in arms], axis=1)}
    if path.exists():
        with np.load(path, allow_pickle=False) as source:
            if any(not np.array_equal(source[field], values) for field, values in arrays.items()):
                raise ValueError("Existing joint candidate file differs from verified exports")
    else:
        atomic_file(path, lambda handle: np.savez(handle, **arrays))
    return path, arms, tokens, sessions, role


def summarize(scores, arms, recordings):
    groups, recording = np.unique(recordings, return_inverse=True)
    counts = np.bincount(recording)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    resamples = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=DRAWS)
    denominators = resamples @ counts
    measurements = {(method, seed): scores[:, i] * 100. for i, (method, seed) in enumerate(arms)}
    results = {}
    for method in METHODS:
        seed_values = [(seed, measurements[(method, seed)]) for seed in SEEDS if (method, seed) in measurements]
        if not seed_values:
            continue
        diffs = [(seed, values - measurements[("bc", seed)]) for seed, values in seed_values]
        series = np.stack([delta for _, delta in diffs]).mean(0)
        totals = np.bincount(recording, weights=series)
        interval = np.quantile(resamples @ totals / denominators, [.025, .975]).tolist()
        results[method] = {"mean_points": float(np.stack([value for _, value in seed_values]).mean()),
                           "paired_delta_bc_points": float(series.mean()), "recording_bootstrap95": interval,
                           "seeds": {seed: {"mean_points": float(values.mean()),
                                            "paired_delta_bc_points": float(delta.mean())}
                                     for (seed, values), (_, delta) in zip(seed_values, diffs, strict=True)}}
    return results


def run(args):
    if not 1 <= args.workers_per_protocol * 2 <= len(os.sched_getaffinity(0)):
        raise ValueError("Reserve the required CPU workers for both official protocols")
    out = local_output(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path, arms, tokens, sessions, role = combine(args.bundle, args.export, out, args.confirmation)
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
                       OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

    def score(protocol):
        folder = out / f"edge-student-{role}-{out.parent.name}-{protocol}"
        if not (folder / "complete.json").exists():
            if folder.exists():
                folder.rename(out / f"{protocol}-incomplete-{uuid4().hex}")
            with (out / f"{protocol}.log").open("a") as log:
                subprocess.run([sys.executable, "-B", str(TASK / "src/score_candidates.py"), "--split", "TRAIN",
                                "--protocol", protocol, "--input", str(path), "--output", str(folder),
                                "--batch-size", str(len(arms)), "--workers", str(args.workers_per_protocol),
                                "--verify-per-scene", str(len(arms))],
                               cwd=TASK, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)
        proof = read(folder / "complete.json")
        if (proof["protocol"] != protocol or proof["split"] != "TRAIN" or proof["input_sha256"] != sha(path)
                or proof["verified"] != len(tokens) * len(arms)
                or any(sha(folder / file) != digest for file, digest in proof["files_sha256"].items())
                or load(folder / "tokens.npy").tolist() != tokens
                or max(proof["max_error_by_metric"].values()) >= 1e-6):
            raise ValueError(f"Could not independently verify singleton-equivalent {protocol} scores")
        values = load(folder / "metrics.npy")
        scalar = PROTOCOLS[protocol]
        return protocol, {"metric": scalar, "singleton_verifications": proof["verified"],
                          "native_receipt_sha256": sha(folder / "complete.json"),
                          "scores": summarize(values[:, :, proof["metric_names"].index(scalar)], arms, sessions)}

    with ThreadPoolExecutor(len(PROTOCOLS)) as executor:
        protocols = dict(executor.map(score, PROTOCOLS))
    result = {"status": "EDGE_NATIVE_TRAIN_PANEL_COMPLETE", "role": role, "scenes": len(tokens),
              "recordings": len(set(sessions)), "bootstrap_draws": DRAWS, "bootstrap_seed": BOOTSTRAP_SEED,
              "plans_sha256": sha(path), "protocols": protocols}
    json_file(out / "complete.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--export", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--confirmation", type=Path)
    parser.add_argument("--workers-per-protocol", type=int, default=8)
    print(run(parser.parse_args()), flush=True)
