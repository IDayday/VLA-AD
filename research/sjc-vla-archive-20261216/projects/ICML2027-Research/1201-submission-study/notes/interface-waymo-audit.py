"""Inventory native trajectories against rated anchors and check one known dev fixture.

No validation anchor ratings enter the inventory. The RFS identity check uses a
previously published three-scene smoke fixture, not a held-out label collection.
"""

import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path

import numpy as np


ADAPTATION = Path("/mnt/workspace/Alpamayo/1127-wod-e2e-adaptation")
REVISION = "99a4cb3ff07e2fe06c2ce73da001f850f628e45a"
METRIC = ADAPTATION / "runtime" / f"waymo-open-dataset-{REVISION}" / (
    "src/waymo_open_dataset/metrics/python/rater_feedback_utils.py"
)


def load(path):
    return json.loads(path.read_text())


def compare_anchor_geometry():
    path = ADAPTATION / "work/dsw-baseline-20261122"
    records = load(path / "validation/labels.json")
    geometry = {name: item["references"] for name, item in records.items()}
    results = {}
    for model in ["edge", "1.5"]:
        predictions = load(path / f"{model}.json")
        assert predictions.keys() == geometry.keys()
        exact = 0
        nearest = []
        for name, prediction in predictions.items():
            displacements = []
            for reference in geometry[name]:
                points = np.asarray(reference)
                # Same truncation/padding as process_rater_specified_trajectories.
                points = points[np.minimum(np.arange(20), len(points) - 1)]
                exact += int(np.array_equal(points, prediction))
                displacements.append(float(np.linalg.norm(points - prediction, axis=1).max()))
            nearest.append(min(displacements))
        results[model] = {
            "num_native_predictions": len(predictions),
            "num_native_equals_anchor": exact,
            "min_across_scenes_of_nearest_anchor_max_waypoint_error_m": min(nearest),
        }
    return {
        "target_frames": len(geometry),
        "unique_scene_prefixes": len({name.rsplit("-", 1)[0] for name in geometry}),
        "num_anchors_per_frame": dict(Counter(len(refs) for refs in geometry.values())),
        "baseline_seed": 20261122,
        "models": results,
    }


def check_metric_on_old_smoke():
    metric_spec = importlib.util.spec_from_file_location("waymo_official_rfs", METRIC)
    metric = importlib.util.module_from_spec(metric_spec)
    metric_spec.loader.exec_module(metric)
    fixture = ADAPTATION / "work/dsw-smoke"
    records = load(fixture / "validation/labels.json")
    first_id = sorted(records)[0]
    row = records[first_id]
    pred = np.asarray(load(fixture / "validation-edge.json")[first_id])
    alternate = pred.copy()
    alternate[:9, 1] += np.sin(np.pi * np.arange(1, 10) / 10)
    assert np.array_equal(pred[[11, 19]], alternate[[11, 19]])
    refs = [np.array(points) for points in row["references"]]
    scores = [
        float(
            metric.get_rater_feedback_score(
                trajectory[None, None], np.ones((1, 1)), [refs],
                [np.array(row["scores"])], np.array([row["initial_speed"]]),
            )["rater_feedback_score"][0]
        )
        for trajectory in (pred, alternate)
    ]
    assert scores[0] == scores[1]
    return {
        "development_fixture": first_id,
        "maximum_difference_m": float(np.linalg.norm(pred - alternate, axis=1).max()),
        "max_evaluation_waypoint_difference_m": 0.0,
        "two_official_scores": scores,
        "includes_human_judgment_of_modified_prediction": False,
    }


if __name__ == "__main__":
    print(json.dumps({
        "official_metric_revision": REVISION,
        "official_metric_sha256": hashlib.sha256(METRIC.read_bytes()).hexdigest(),
        "inventory": compare_anchor_geometry(),
        "metric_identity_fixture": check_metric_on_old_smoke(),
    }, indent=2, allow_nan=False))
