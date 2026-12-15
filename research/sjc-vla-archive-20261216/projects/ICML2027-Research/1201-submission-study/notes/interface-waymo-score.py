"""Open frozen held-out human ratings only after the prediction receipt exists."""

import hashlib
import json
import math

import numpy as np
from scipy.stats import binomtest

from interface_waymo_split import MANIFEST, OUT, VALIDATION, anchor_hash, read


def uncertainty(flags):
    successes = int(np.sum(flags))
    total = len(flags)
    interval = binomtest(successes, total).proportion_ci(0.95, method="exact")
    return {"count": successes, "denominator": total, "fraction": successes / total,
            "exact_95_interval": [interval.low, interval.high]}


def score():
    pred_path = OUT / "predictions.json"
    predictions = read(pred_path)
    records = read(VALIDATION / "labels.json")
    truths = []
    for row in predictions:
        source = records[row["frame"]]
        anchor = [anchor_hash(ref) for ref in source["references"]].index(row["target"])
        truths.append(source["scores"][anchor])
    truths = np.array(truths)
    predictors = list(predictions[0]["predictions"])
    cal = np.array([row["split"] == "calibration" for row in predictions])
    assert cal.sum() == 80 and (~cal).sum() == 127
    rng = np.random.default_rng(44891)
    trials = rng.integers(0, (~cal).sum(), size=(10000, (~cal).sum()))
    absolute_error, stats = {}, {}
    residual_index = math.ceil((int(cal.sum()) + 1) * .9) - 1
    for method in predictors:
        point = np.array([row["predictions"][method] for row in predictions])
        residual = np.abs(truths - point)
        absolute_error[method] = residual[~cal]
        radius = float(np.sort(residual[cal])[residual_index])
        low = np.maximum(point[~cal] - radius, 0.0)
        high = np.minimum(point[~cal] + radius, 10.0)
        stats[method] = {
            "mae": float(residual[~cal].mean()),
            "within_one": uncertainty(residual[~cal] <= 1.0),
            "conformal_90": {
                "calibration_radius": radius, "mean_clipped_width": float(np.mean(high - low)),
                "coverage": uncertainty((low <= truths[~cal]) & (truths[~cal] <= high)),
            },
        }
    pairs = [
        ("zero", "two"), ("two_shuffled", "two"), ("two_mean", "two"), ("nearest", "two"),
        ("two_anchor_official_rfs", "two"), ("future_zero", "future_two"), ("zero", "future_zero"),
    ]
    diffs = {}
    for baseline, method in pairs:
        change = absolute_error[baseline] - absolute_error[method]
        bounds = np.quantile(change[trials].mean(axis=1), [.025, .975])
        diffs[f"{baseline}_minus_{method}"] = {
            "mean_mae_reduction": float(change.mean()), "paired_bootstrap_95": bounds.tolist(),
            "num_lower_error": int((change > 0).sum()), "num_same_error": int((change == 0).sum()),
        }
    primary = diffs["zero_minus_two"]
    return {
        "manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        "predictions_sha256": hashlib.sha256(pred_path.read_bytes()).hexdigest(),
        "train_distinct_scenes": 270, "train_labeled_anchors": 810, "cal_distinct_scenes": 80,
        "test_distinct_scenes": 127, "test_revealed_support_ratings": 254,
        "test_hidden_original_ratings": 127, "metrics": stats, "comparisons": diffs,
        "primary_practical_gate_met": bool(primary["mean_mae_reduction"] >= .25
                                           and primary["paired_bootstrap_95"][0] > 0),
    }


if __name__ == "__main__":
    report = score()
    (OUT / "evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Primary", report["comparisons"]["zero_minus_two"])
    print("Practical gate met", report["primary_practical_gate_met"])
