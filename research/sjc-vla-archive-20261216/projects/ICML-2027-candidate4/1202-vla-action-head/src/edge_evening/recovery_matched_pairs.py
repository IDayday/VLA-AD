"""Pair completed native recovery runs with their matched exposure and fixed deployment controls."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from transfer_new import digest, read, unchanged


TASK = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TASK / "src/edge_proposals"))
from point_external_pairs import BINDING, HARD_MAPPING, METRICS, load_cohort, load_mapping, official_rows, scene_scores


RECOVERY = TASK / "runtime/edge-source-recovery"
LOCAL = TASK / "runtime/edge-local-consensus"
NOMINEE = "behavior-pull-e80-r400"
TREATMENTS = ("live-expert-recovery-mean", "recorded-recovery-mean")
CONTROLS = ("baseline-mean", "repeat-clean-mean", "copy-clean-label-mean", NOMINEE, "six-components")


def attain(study, split, protocol):
    folder = study / "official" / split
    native = folder / f"native-{protocol}"
    receipt = read(native / "complete.json")
    verified = read(folder / f"{protocol}-verified.json")
    ex = folder / "exports.json"
    if (verified["native_sha256"] != digest(native / "complete.json") or verified["export_sha256"] != digest(ex)
            or read(ex)["bound"] != digest(study / "frozen-policy.json") or receipt["protocol"] != protocol
            or {k: v["sha256"] for k, v in receipt["predictions"].items()} != read(ex)["files"] or not receipt["full_split_covered"]):
        raise ValueError(f"Changed native recovery or reference receipt at {folder}")
    return native, receipt, read(ex)["aliases"]


def summarize(values, labels, metrics):
    groups, ix, counts = np.unique(labels, return_inverse=True, return_counts=True)
    draws = np.random.default_rng(271106).multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=10000)
    denominator = (draws @ counts)[:, None]
    pairs = {}
    for a in TREATMENTS:
        for b in CONTROLS:
            delta = values[a] - values[b]
            sums = np.stack([np.bincount(ix, weights=x) for x in delta.T], axis=1)
            ci = np.quantile(draws @ sums / denominator, [0.025, 0.975], axis=0).T
            pairs[f"{a} minus {b}"] = {metric: {"diff": float(d), "ci95": y.tolist()}
                                       for metric, d, y in zip(metrics, delta.mean(0), ci, strict=True)}
    return {"recordings": len(groups), "paired": pairs}


def main():
    results, proofs = {}, {}
    for protocol in ("v2", "v1", "navhard"):
        split = "NAVHARD" if protocol == "navhard" else "TEST"
        runs = [attain(x, split, protocol) for x in (RECOVERY, LOCAL)]
        proofs[protocol] = [digest(n / "complete.json") for n, _, _ in runs]
        refs = {key: run for run, arms in zip(runs, ((*TREATMENTS, *CONTROLS[:3]), CONTROLS[3:]), strict=True) for key in arms}
        if protocol == "navhard":
            ids = load_cohort(BINDING.read_bytes(), split)
            group = load_mapping(HARD_MAPPING.read_bytes(), ids, ids)
            native, proof, aliases = runs[0]
            frame = pd.read_csv(native / aliases[CONTROLS[0]] / "per-scene.csv.gz", dtype={"token": str},
                                usecols=["log_name", "token"]).set_index("token")
            labels = [frame.loc[a, "log_name"].rsplit("_", 2)[0] for a, _ in group]
            if len(group) != 225 or len(set(labels)) != 34 or any(p["hard_mapping_sha256"] != digest(HARD_MAPPING) for _, p, _ in runs):
                raise ValueError("Changed native group identity")
            values = {k: official_rows(n, p, alias[k], set(ids), group) * 100 for k, (n, p, alias) in refs.items()}
            results[protocol] = summarize(values, labels, METRICS)
        else:
            frames = {k: scene_scores(n, p, alias[k]) for k, (n, p, alias) in refs.items()}
            reference = frames[CONTROLS[0]]
            if protocol == "v2":
                labels_test = reference.log_name.str.rsplit("_", n=2).str[0]
            if len(set(labels_test)) != 44 or any(not row.index.equals(labels_test.index) for row in frames.values()):
                raise ValueError("Changed common NAVTEST cohort")
            results[protocol] = summarize({k: 100 * v[["score"]].to_numpy() for k, v in frames.items()}, labels_test, ("score",))
    unchanged(RECOVERY / "official/matched-exposure-pairs.json", {"status": "COMPLETE_PAIRED_RECOVERY_CHECK", "native": proofs,
                                                                 "bootstrap": 10000, "results": results})


if __name__ == "__main__":
    main()
