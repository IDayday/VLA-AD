"""Post hoc diagnostic: isolate the selection design using visible grades alone.

The primary results were already open before this comparator was proposed.
Fixed models fit development only, with no hyperparameter search.
"""

import json

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LinearRegression

from interface_waymo_split import MANIFEST, OUT, VALIDATION, anchor_hash, read


def get_rows():
    data = read(VALIDATION / "labels.json")
    features, labels, splits = [], [], []
    for scene in read(MANIFEST):
        row = data[scene["frame"]]
        scores = {anchor_hash(points): value for points, value in zip(row["references"], row["scores"], strict=True)}
        targets = sorted(scores) if scene["split"] == "development" else [scene["target"]]
        for target in targets:
            a, b = sorted(value for anchor, value in scores.items() if anchor != target)
            features.append([a + b, a, b, b - a])
            labels.append(scores[target])
            splits.append(scene["split"])
    return np.asarray(features), np.array(labels), np.array(splits)


if __name__ == "__main__":
    x, y, splits = get_rows()
    dev, test = splits == "development", splits == "test"
    all_predictions = read(OUT / "predictions.json")
    full_pred = np.array([r["predictions"]["two"] for r in all_predictions if r["split"] == "test"])
    zero_pred = np.array([r["predictions"]["zero"] for r in all_predictions if r["split"] == "test"])
    rng = np.random.default_rng(44891)
    trials = rng.integers(0, test.sum(), size=(10000, test.sum()))
    report = {}
    for name, model, inputs in [
        ("linear_sum", LinearRegression(), x[:, :1]),
        ("score_only_trees", ExtraTreesRegressor(
            n_estimators=300, min_samples_leaf=6, max_features=1.0, random_state=4901, n_jobs=1,
        ), x),
    ]:
        model.fit(inputs[dev], y[dev])
        guess = np.clip(model.predict(inputs[test]), 0, 10)
        error = np.abs(y[test] - guess)
        entry = {
            "test_mae": float(error.mean()), "within_one_count": int((error <= 1).sum()),
            "test_denominator": int(test.sum()),
        }
        for alternative, predictions in [("full_two", full_pred), ("zero", zero_pred)]:
            change = error - np.abs(y[test] - predictions)
            entry[f"mae_minus_{alternative}"] = float(change.mean())
            entry[f"paired_95_minus_{alternative}"] = np.quantile(change[trials].mean(axis=1), [.025,.975]).tolist()
        if name == "linear_sum":
            entry["intercept"] = float(model.intercept_)
            entry["coefficient_of_sum"] = float(model.coef_[0])
        report[name] = entry
    (OUT / "posthoc-triplet.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))
