"""Summarize TRAIN scene-level NAVSIM scores after averaging the three seeds."""

import argparse
from collections import Counter

import numpy as np
import pandas as pd

from batch_contract import COUNTS, RESOURCES, SEEDS, TASK, read, sha256, write


def summarize(run, version=2, model="il"):
    acceptance = read(run / f"accepted/v{version}/acceptance.json")
    train = acceptance["scores"][str(version)]["TRAIN"]
    if acceptance["status"] != "accepted" or not train["full"]:
        raise ValueError(f"Expected accepted full v{version} TRAIN scores")
    manifest = read(RESOURCES / "nav-scoring.json")["TRAIN"]
    tokens = pd.Index(sorted(row["token"] for row in manifest), name="token")
    if not tokens.is_unique or len(tokens) != train["scenes"] or len(tokens) != COUNTS["TRAIN"]:
        raise ValueError("Invalid TRAIN token population")

    fields = list(train["rows"][0]["metric_values"])
    stage = {1: "v1-train", 2: "v2-single"}[version]
    frames = []
    sources = {}
    for seed in SEEDS:
        reference, = (r for r in train["rows"] if r["model"] == model and r["seed"] == seed)
        path = run / f"nav-score/{stage}/v{version}-TRAIN/summary/{model}-{seed}.csv.gz"
        frame = pd.read_csv(path, dtype={"token": str}, float_precision="round_trip")
        frame = frame.set_index("token", verify_integrity=True).sort_index()
        if not (frame.index.equals(tokens) and frame.model.eq(model).all() and frame.seed.eq(seed).all()):
            raise ValueError(f"Invalid {model.upper()} seed or tokens in {path}")
        values = frame[["score", *fields]]
        expected_counts = [len(tokens), *(reference["metric_counts"][key] for key in fields)]
        expected_means = [reference["value"], *(reference["metric_values"][key] for key in fields)]
        np.testing.assert_array_equal(values.count(), expected_counts)
        np.testing.assert_allclose(values.mean() * 100, expected_means, rtol=1e-10)
        if frames:
            np.testing.assert_array_equal(values.isna(), np.isnan(frames[0]))
        frames.append(values.to_numpy())
        sources[str(path.relative_to(TASK))] = sha256(path)

    runs = np.stack(frames)
    means = runs.mean(axis=0)
    score = means[:, 0]
    cohorts = {}
    for name, mask in (("zero", score == 0), ("below70", score < 0.7)):
        metrics = {}
        for col, field in enumerate(fields, start=1):
            values = means[mask, col]
            metrics[field] = {
                "valid": int(np.isfinite(values).sum()),
                "zero": int((values == 0).sum()),
                "below_full": int((values < 1).sum()),
                "mean_100": float(np.nanmean(values) * 100),
            }
        seed_zero_counts = (runs[:, mask, 0] == 0).sum(axis=0).tolist()
        cohorts[name] = {"scenes": int(mask.sum()), "zero_seeds": dict(Counter(seed_zero_counts)),
                         "metrics": metrics}
    return {"split": "TRAIN", "model": model, "seeds": SEEDS, "scenes": len(tokens),
            "cohorts": cohorts, "sources_sha256": sources}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", type=int, choices=(1, 2), default=2)
    parser.add_argument("--model", choices=("il", "rl"), default="il")
    args = parser.parse_args()
    run = TASK / "work/sdk20-rerun"
    write(run / f"{args.model}-v{args.version}-train-failures.json", summarize(run, args.version, args.model))
