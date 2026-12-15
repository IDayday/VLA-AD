"""Evaluate two previously frozen calibration controls on native full NavHard."""

import argparse
import json
import os
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from calibrate import ROOT, SEEDS, TASK, checkpoint, model_from_weights, read, sha, write
from edge_full_support.evaluate import EVAL, LOCK, locked, selected

sys.path.insert(0, str(TASK / "src/edge_proposals"))
from full_eval import external_observation
from navhard_pairing import BINDING, HARD_MAPPING, METRICS, load_cohort, load_mapping, official_rows
from navhard_rows import bind as lossless_index


DEST = ROOT / "navhard-refit-followup-v1"
PREVIOUS = EVAL / "NAVHARD" / "official-navhard"
POLICIES = ("soft-teacher", "native-student")
BASES = ("original", "native-soft-mix", "teacher-native-soft-mix")
CONTRACT = TASK / "research/edge-full-support-navhard-followup.md"


def frozen():
    grid = locked()
    prior = read(PREVIOUS / "complete.json")
    if (prior["status"], prior["protocol"], prior["split"], prior["scenes"], prior["groups"]) != (
            "complete", "navhard", "NAVHARD", 5912, 225):
        raise ValueError("Existing six frozen comparison arms must be official full NavHard")
    weights = {f"{method}-{seed}": grid["weights"][f"{method}-{seed}"] for method in POLICIES for seed in SEEDS}
    return {"status": "NAVHARD_REFIT_CONTROLS_LOCKED", "design_sha256": sha(LOCK), "source_sha256": sha(CONTRACT),
            "native_controls_sha256": sha(PREVIOUS / "complete.json"), "weights": weights}


@torch.inference_mode()
def export(smoke):
    proof = frozen()
    stored = DEST / "freeze.json"
    if stored.exists() and proof != read(stored):
        raise ValueError("Follow-up inputs changed")
    if not stored.exists():
        write(stored, proof)
    mapped, past, binding_sha = external_observation("sft-g2", "NAVHARD")
    lengths = np.char.str_len(mapped.tokens.astype(str))
    if len(lengths) != 5912 or dict(zip(*np.unique(lengths, return_counts=True), strict=True)) != {16: 450, 17: 5462}:
        raise ValueError("Native NavHard token identity changed")
    indices = np.arange(len(lengths)) if not smoke else np.r_[np.flatnonzero(lengths == 16)[:4], np.flatnonzero(lengths == 17)[:4]]
    models = {f"{method}-{seed}": model_from_weights(checkpoint(seed, method), proof["weights"][f"{method}-{seed}"])
              for method in POLICIES for seed in SEEDS}
    results = {name: [] for name in models}
    for start in range(0, len(indices), 32):
        index = indices[start:start + 32]
        batch = mapped.gather(index)
        for name, model in models.items():
            poses, logits = model(batch["z"], batch["query"], torch.from_numpy(past[index]))
            results[name].append(selected(poses, logits).numpy())
    root = DEST / "smoke" if smoke else DEST
    files = {}
    for name, parts in results.items():
        output = np.concatenate(parts)
        if output.shape != (len(indices), 8, 3) or not np.isfinite(output).all():
            raise ValueError(f"Invalid frozen NavHard rollout for {name}")
        path = root / f"{name}.json"
        write(path, dict(zip(mapped.tokens[indices].tolist(), output.tolist(), strict=True)))
        files[name] = sha(path)
    receipt = {"status": "NAVHARD_REFIT_CONTROL_EXPORT_COMPLETE", "rows": len(indices), "synthetic_u17": int((lengths[indices] == 17).sum()),
               "predictions": files, "observations_sha256": binding_sha, "freeze_sha256": sha(stored)}
    write(root / "exports.json", receipt)
    return receipt


def compare(folder, current, original):
    cohort = load_cohort(BINDING.read_bytes(), "NAVHARD")
    mapping = load_mapping(HARD_MAPPING.read_bytes(), cohort, cohort)
    common = set(cohort)
    values = {key: official_rows(path, receipt, key, common, mapping) for path, receipt in ((folder, current), (PREVIOUS, original))
              for key in receipt["models"]}
    score_path = folder / next(iter(current["models"])) / "per-scene.csv.gz"
    sources = pd.read_csv(score_path, usecols=["token", "log_name"], dtype={"token": str}).set_index("token")["log_name"]
    sources = sources.str.rsplit("_", n=2).str[0]
    labels = np.array([(sources[a], sources[b]) for a, b in mapping])
    if len(set(labels[:, 0])) != 34 or not np.array_equal(labels[:, 0], labels[:, 1]):
        raise ValueError("Expected 34 original recording groups covering the 225 native mapping groups")
    units = {"mapping_groups": np.arange(len(mapping)), "source_recordings": labels[:, 0]}
    bootstrap = {}
    for name, grouping in units.items():
        g, ix = np.unique(grouping, return_inverse=True)
        draw = np.random.default_rng(270994).multinomial(len(g), np.full(len(g), 1 / len(g)), size=10000)
        bootstrap[name] = (len(g), ix, draw, draw @ np.bincount(ix))
    pairs = [(p, b) for p in POLICIES for b in BASES] + [("native-student", "soft-teacher")]
    results = {}
    for policy, baseline in pairs:
        diff = np.mean([values[f"{policy}-{seed}"] - values[f"{baseline}-{seed}"] for seed in SEEDS], axis=0)
        output = {"points": dict(zip(METRICS, (diff.mean(axis=0) * 100).tolist(), strict=True)), "bootstrap": {}}
        for name, (count, index, draw, denominator) in bootstrap.items():
            totals = np.stack([np.bincount(index, weights=column) for column in diff.T], axis=1)
            ci = np.quantile(draw @ totals / denominator[:, None] * 100, [0.025, 0.975], axis=0).T
            output["bootstrap"][name] = {"groups": count, "intervals95": dict(zip(METRICS, ci.tolist(), strict=True))}
        results[f"{policy}_minus_{baseline}"] = output
    return {"per_seed_points": {name: dict(zip(METRICS, (data.mean(axis=0) * 100).tolist(), strict=True))
                                for name, data in values.items()}, "paired": results}


def benchmark():
    official = DEST / "official-navhard"
    if not (DEST / "exports.json").is_file():
        export(False)
    ex = read(DEST / "exports.json")
    freeze = DEST / "freeze.json"
    if (ex["rows"], ex["synthetic_u17"], ex["freeze_sha256"]) != (5912, 5462, sha(freeze)) or read(freeze) != frozen():
        raise ValueError("Proposed full evaluator inputs are incompatible with the follow-up freeze")
    arguments = []
    for name, digest in ex["predictions"].items():
        path = DEST / f"{name}.json"
        if sha(path) != digest:
            raise ValueError("Frozen predictions changed after export")
        arguments.extend(["--predictions", f"{name}={path}"])
    if not (official / "complete.json").exists():
        with TemporaryDirectory(dir=DEST, prefix=".score-") as tmp:
            path = os.path.join(tmp, "native")
            workers = str(len(os.sched_getaffinity(0)))
            subprocess.run([sys.executable, "-B", str(TASK / "src/score_policies.py"), "--split", "NAVHARD", "--protocol", "navhard",
                            "--workers", workers, "--output", path, *arguments], check=True,
                           env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
            os.rename(path, official)
    current = read(official / "complete.json")
    original = read(PREVIOUS / "complete.json")
    if ((current["status"], current["split"], current["protocol"], current["full_split_covered"], current["scenes"], current["groups"])
            != ("complete", "NAVHARD", "navhard", True, 5912, 225) or set(current["models"]) != set(ex["predictions"])
            or current["hard_mapping_sha256"] != original["hard_mapping_sha256"] or current["hard_mapping_sha256"] != sha(HARD_MAPPING)
            or any(current["predictions"][name]["sha256"] != digest for name, digest in ex["predictions"].items())):
        raise ValueError("Native follow-up did not complete the full paired benchmark")
    lossless = lossless_index(official)
    result = {"status": "NAVHARD_REFIT_CONTROLS_PAIRED_COMPLETE", "scenes": 5912, "mapping_groups": 225, "source_recordings": 34,
              "seeds": SEEDS, "paired_training_seeds": True, "draws": 10000, "bootstrap_seed": 270994,
              "followup_receipt_sha256": sha(official / "complete.json"), "baseline_receipt_sha256": sha(PREVIOUS / "complete.json"),
              "lossless_index_sha256": lossless["lossless_tokens_sha256"], **compare(official, current, original)}
    write(DEST / "complete.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "benchmark"))
    phase = parser.parse_args().phase
    torch.set_num_threads(2 if phase == "smoke" else 8)
    print(json.dumps(export(True) if phase == "smoke" else benchmark(), sort_keys=True), flush=True)
