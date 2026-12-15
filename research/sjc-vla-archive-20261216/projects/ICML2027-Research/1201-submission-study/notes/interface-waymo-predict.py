"""Fit the frozen masked-anchor models, then write predictions before opening target scores."""

import hashlib
import importlib.util
import json
from collections import defaultdict

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from interface_waymo_split import ADAPTATION, MANIFEST, OUT, VALIDATION, anchor_hash, digest, read


REVISION = "99a4cb3ff07e2fe06c2ce73da001f850f628e45a"
METRIC = ADAPTATION / "runtime" / f"waymo-open-dataset-{REVISION}" / (
    "src/waymo_open_dataset/metrics/python/rater_feedback_utils.py"
)
SPEC = importlib.util.spec_from_file_location("waymo_official_rfs", METRIC)
RFS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RFS)


def fixed_waypoints(points):
    points = np.asarray(points, dtype=np.float64)
    if not len(points):
        raise ValueError("A selected trajectory is empty")
    return points[np.minimum(np.arange(20), len(points) - 1)]


def path_features(path):
    steps = np.diff(path, axis=0, prepend=np.zeros((1, 2)))
    speed = 4 * np.linalg.norm(steps, axis=1)
    return np.r_[
        path[[3, 7, 11, 15, 19]].ravel(), speed.sum() / 4,
        speed.min(), speed.max(), speed.std(), np.abs(np.diff(speed)).max(),
        np.ptp(path[:, 1]), np.max(np.abs(steps[:, 1])),
    ]


def pair_features(target, other):
    delta = target - other
    norm = np.linalg.norm(delta, axis=1)
    return np.r_[norm.mean(), norm.max(), norm[[3, 11, 19]], delta[[11, 19]].ravel()]


def geometry_features(target, pair, history):
    speed = np.linalg.norm(history["velocity"], axis=1)
    known = [
        speed[-1], speed.mean(), speed.std(), history["longitudinal_accel"],
        *[float(history["intent"] == value) for value in ("GO_LEFT", "GO_RIGHT", "GO_STRAIGHT")],
    ]
    return np.r_[
        known, path_features(target), path_features(pair[0]), path_features(pair[1]),
        pair_features(target, pair[0]), pair_features(target, pair[1]), pair_features(*pair),
    ]


def support_features(row, labels):
    pair = list(row["pair"])
    official = RFS.get_rater_feedback_score(
        row["target_path"][None, None], np.ones((1, 1)), [pair], [np.array(labels)],
        np.array([row["speed"]]),
    )["rater_feedback_score"][0]
    return [*labels, np.mean(labels), labels[0] - labels[1], official]


def read_inputs():
    source = read(VALIDATION / "labels.json")
    futures = read(OUT / "logged-futures.json")
    rows = []
    for item in read(MANIFEST):
        frame = item["frame"]
        record = source[frame]
        history = read(VALIDATION / frame / "input.json")["ego"]
        original = record["references"]
        slot_by_hash = {anchor_hash(points): index for index, points in enumerate(original)}
        paths = {key: fixed_waypoints(original[index]) for key, index in slot_by_hash.items()}
        assert sorted(paths) == item["geometry_hashes"] and len(paths) == 3
        development = item["split"] == "development"
        targets = sorted(paths) if development else [item["target"]]
        for view, key in enumerate(targets):
            target = paths[key]
            distance = {k: float(np.linalg.norm(target - path, axis=1).mean()) for k, path in paths.items()}
            neighbors = sorted((k for k in paths if k != key), key=lambda k: (distance[k], k))
            pair = [paths[k] for k in neighbors]
            future = fixed_waypoints(futures[frame])
            row = {
                "key": key, "frame": frame, "scene": item["scene"], "split": item["split"],
                "view": view, "target_path": target, "pair": pair, "speed": record["initial_speed"],
                "base": geometry_features(target, pair, history),
                "future": np.r_[pair_features(target, future), pair_features(pair[0], future),
                                pair_features(pair[1], future)],
                "support": [record["scores"][slot_by_hash[k]] for k in neighbors],
                "slot": slot_by_hash[key],
            }
            if development:
                row["truth"] = record["scores"][slot_by_hash[key]]
            rows.append(row)
    return rows


def assign_sham(rows):
    buckets = defaultdict(list)
    for row in rows:
        buckets[row["split"], row["view"]].append(row)
    for bucket in buckets.values():
        ordered = sorted(bucket, key=lambda row: digest("waymo-sham-v1|" + row["scene"]))
        for i, row in enumerate(ordered):
            donor = ordered[(i + 1) % len(ordered)]
            assert donor["scene"] != row["scene"]
            row["sham"] = donor["support"]


def predictions():
    rows = read_inputs()
    assign_sham(rows)
    train = np.array([row["split"] == "development" for row in rows])
    truth = np.array([row["truth"] for row in rows if "truth" in row])
    slot_means = {
        slot: np.mean([row["truth"] for row in rows if "truth" in row and row["slot"] == slot])
        for slot in range(3)
    }
    for row in rows:
        row["actual_input"] = support_features(row, row["support"])
        row["sham_input"] = support_features(row, row["sham"])
        row["guesses"] = {
            "development_mean": float(truth.mean()), "original_slot_mean": slot_means[row["slot"]],
            "two_mean": row["actual_input"][2], "nearest": row["support"][0],
            "two_anchor_official_rfs": row["actual_input"][-1],
        }
    configs = [
        ("zero", None, False), ("two", "actual_input", False), ("two_shuffled", "sham_input", False),
        ("future_zero", None, True), ("future_two", "actual_input", True),
    ]
    for name, support, include_future in configs:
        matrix = np.stack([
            np.r_[row["base"], row["future"] if include_future else [],
                  row[support] if support else np.zeros(5)] for row in rows
        ])
        regressor = ExtraTreesRegressor(
            n_estimators=300, min_samples_leaf=6, max_features=1.0, random_state=4901, n_jobs=1,
        )
        regressor.fit(matrix[train], truth)
        for row, score in zip((row for row in rows if row["split"] != "development"),
                              regressor.predict(matrix[~train]), strict=True):
            row["guesses"][name] = float(score)
    return [{"frame": row["frame"], "scene": row["scene"], "target": row["key"],
             "split": row["split"], "predictions": row["guesses"]}
            for row in rows if row["split"] != "development"]


if __name__ == "__main__":
    blob = json.dumps(predictions(), indent=2, allow_nan=False) + "\n"
    destination = OUT / "predictions.json"
    if destination.exists() and destination.read_text() != blob:
        raise RuntimeError("Existing frozen predictions changed")
    destination.write_text(blob)
    print("Prediction receipt", hashlib.sha256(blob.encode()).hexdigest())
