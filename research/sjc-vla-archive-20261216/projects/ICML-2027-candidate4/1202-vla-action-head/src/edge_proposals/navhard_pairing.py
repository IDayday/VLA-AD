"""Reproduce official NavHard group averages and compare the frozen G2 policies."""

import json

import numpy as np
import pandas as pd

from full_eval import RESULTS, verify_lock
from score_navsim import BINDING, HARD_MAPPING, load_cohort, load_mapping
from source import OUT as CONTROLS, read, sha
from train import json_file


METRICS = ("value", "stage1", "stage2")


def official_rows(directory, receipt, model, cohort, mapping):
    file = directory / model / "per-scene.csv.gz"
    metrics = receipt["models"][model]
    if sha(file) != metrics["files_sha256"][file.name]:
        raise ValueError(f"Changed native per-scene scores for {model}")
    frame = pd.read_csv(file, usecols=["token", "score", "weight"], dtype={"token": str}).set_index("token")
    if (not frame.index.is_unique or set(frame.index) != cohort or not frame["score"].between(0, 1).all()
            or not np.isfinite(frame["weight"]).all() or (frame["weight"] < 0).any()):
        raise ValueError(f"Incomplete native NavHard scores for {model}")

    def weighted(tokens):
        rows = frame.loc[list(tokens)]
        if rows["weight"].sum() <= 0:
            raise ValueError(f"No native weight for {model}/{tokens}")
        return np.average(rows["score"], weights=rows["weight"])

    groups = []
    for stage1, pairs in mapping.items():
        first = np.array([weighted((token,)) for token in stage1])
        second = np.array([weighted(tokens) for tokens in zip(*pairs, strict=True)])
        groups.append(((first * second).mean(), first.mean(), second.mean()))
    values = np.asarray(groups)
    if not np.allclose(values.mean(axis=0) * 100, [metrics[m] for m in METRICS], rtol=0, atol=1e-8):
        raise ValueError(f"Paired group contributions differ from the original official reduction for {model}")
    return values


def metrics(values):
    return dict(zip(METRICS, (values.mean(axis=0) * 100).tolist(), strict=True))


def compare():
    nomination = verify_lock()["nomination"]
    bone, method = nomination["bone"], nomination["method"]
    world = RESULTS / "NAVHARD" / bone
    controls = CONTROLS / "benchmark-v1" / "NAVHARD" / bone
    world_proof, controls_proof = (read(p / "complete.json") for p in (world, controls))
    if world_proof["nomination"] != nomination:
        raise ValueError("NavHard comparisons require the original DESIGN nomination")
    expected = (world_proof["receipts"]["navhard"]["receipt_sha256"],
                controls_proof["protocols"]["navhard"]["native_receipt_sha256"])
    directories = (world / f"world4s-full-{bone}-navhard-navhard", controls / f"edge-full-{bone}-navhard-navhard")
    cohort = load_cohort(BINDING.read_bytes(), "NAVHARD")
    mapping = load_mapping(HARD_MAPPING.read_bytes(), cohort, cohort)
    data = []
    for folder, digest in zip(directories, expected, strict=True):
        native = folder / "complete.json"
        receipt = read(native)
        if (sha(native) != digest or receipt["hard_mapping_sha256"] != sha(HARD_MAPPING)
                or (receipt["status"], receipt["split"], receipt["protocol"], receipt["scenes"], receipt["groups"])
                != ("complete", "NAVHARD", "navhard", 5912, 225) or not receipt["full_split_covered"]):
            raise ValueError(f"Unverified full NavHard result in {folder}")
        data.append({key: official_rows(folder, receipt, key, set(cohort), mapping) for key in receipt["models"]
                     if key.rsplit("-", 1)[0] in ({method} if folder == directories[0] else {"bc", "drivor-v1"})})
    winner, original = data
    world_group = np.stack(list(winner.values())).mean(axis=0)
    groups = len(mapping)
    resample = np.random.default_rng(270994).multinomial(groups, np.full(groups, 1 / groups), size=10000)
    file = directories[0] / next(iter(winner)) / "per-scene.csv.gz"
    frame = pd.read_csv(file, usecols=["token", "log_name"], dtype={"token": str}).set_index("token")
    names = frame["log_name"].str.rsplit("_", n=2).str[0]
    source_pairs = np.array([(names[a], names[b]) for a, b in mapping])
    recordings, ix = np.unique(source_pairs[:, 0], return_inverse=True)
    if len(recordings) != 34 or not np.array_equal(source_pairs[:, 0], source_pairs[:, 1]):
        raise ValueError("NavHard stage-one pairs must share a source recording")
    by_recording = np.random.default_rng(270994).multinomial(len(recordings), np.full(len(recordings), 1 / len(recordings)), size=10000)
    denominators = by_recording @ np.bincount(ix)
    comparisons = {}
    for label in ("bc", "drivor-v1"):
        baseline = np.stack([values for key, values in original.items() if key.rsplit("-", 1)[0] == label]).mean(axis=0)
        delta = world_group - baseline
        ci = np.quantile(resample @ delta * 100 / groups, [0.025, 0.975], axis=0).T
        sums = np.stack([np.bincount(ix, weights=column) for column in delta.T], axis=1)
        recording_ci = np.quantile(by_recording @ sums * 100 / denominators[:, None], [0.025, 0.975], axis=0).T
        comparisons[label] = {"points": metrics(baseline), "delta_points": metrics(delta),
                              "mapping_group_bootstrap95": dict(zip(METRICS, ci.tolist(), strict=True)),
                              "source_recording_bootstrap95": dict(zip(METRICS, recording_ci.tolist(), strict=True))}
    result = {"status": "PAIRED_NAVHARD_MAPPING_BOOTSTRAP_COMPLETE", "analysis": "descriptive_after_frozen_evaluation",
              "scenes": len(cohort), "mapping_groups": groups, "source_recordings": len(recordings), "draws": 10000,
              "bootstrap_seed": 270994,
              "matched_training_seeds": False, "nomination": nomination,
              "official_receipt_sha256": dict(zip(("world", "controls"), expected, strict=True)),
              "world_points": metrics(world_group), "world_by_seed": {seed: metrics(values) for seed, values in winner.items()},
              "controls": comparisons}
    json_file(world / "paired-controls.json", result)
    return result


if __name__ == "__main__":
    print(json.dumps(compare(), sort_keys=True), flush=True)
