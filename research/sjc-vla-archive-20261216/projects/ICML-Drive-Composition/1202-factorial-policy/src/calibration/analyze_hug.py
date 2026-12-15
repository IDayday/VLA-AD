"""Pair the locked HUGSIM phase-calibration arm with the native RL episodes."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/hug"))
from summarize import METRICS, paired_estimator, save

FIELDS = ("scenario_id", "reconstruction", "dataset", "mode", "load_HD_map", "yaml_sha256", "controller", "seed")


def input_arm(folder, arm):
    path = folder / "acceptance.json"
    payload = path.read_bytes()
    accepted = json.loads(payload)
    if not accepted["complete"]:
        raise ValueError(f"Incomplete HUGSIM run at {path}")
    protocol_data = (folder / "protocol.json").read_bytes()
    if hashlib.sha256(protocol_data).hexdigest() != accepted["protocol_sha256"]:
        raise ValueError(f"Panel protocol differs from accepted HUGSIM run at {path}")
    selected = [receipt for receipt in accepted["receipts"] if receipt["case"]["arm"] == arm]
    table = {receipt["case"]["scenario_id"]: receipt for receipt in selected}
    if len(table) != len(selected) or len(table) != 81:
        raise ValueError(f"Expected 81 unique scenarios for {arm} at {path}")
    return table, {"path": str(path), "sha256": hashlib.sha256(payload).hexdigest(),
                   "protocol_sha256": accepted["protocol_sha256"]}, json.loads(protocol_data)


def run(native, treatment, destination):
    base, base_source, base_protocol = input_arm(native, "bb")
    calibrated, calibrated_source, phase_protocol = input_arm(treatment, "phase_rl")
    if set(base) != set(calibrated):
        raise ValueError("HUG calibration and native RL do not cover the same scenario IDs")
    if any(base_protocol[key] != phase_protocol[key] for key in ("heads", "controller", "observation", "noise")):
        raise ValueError("HUGSIM native and calibration panel policy protocols differ")
    weights = {path: digest for path, digest in base_protocol["hashes"].items() if "/weights/" in path}
    expected_fit = hashlib.sha256((ROOT / "results/calibration/fit-v2/fit.json").read_bytes()).hexdigest()
    if len(weights) != 1 or any(phase_protocol["hashes"].get(path) != digest for path, digest in weights.items()):
        raise ValueError("HUGSIM native and calibration panels have different weights")
    if expected_fit not in phase_protocol["hashes"].values():
        raise ValueError("HUGSIM calibration arm has a different frozen fit")
    clusters, cases = [], []
    for name in sorted(base):
        control, phase = base[name], calibrated[name]
        if any(control["case"][field] != phase["case"][field] for field in FIELDS):
            raise ValueError(f"Configuration drift at {name}")
        clusters.append(control["case"]["reconstruction"])
        inputs_match = control["evidence"]["first_input_sha256"] == phase["evidence"]["first_input_sha256"]
        noise_matches = control["evidence"]["first_noise_sha256"] == phase["evidence"]["first_noise_sha256"]
        cases.append({"scenario": name, "reconstruction": clusters[-1], "dataset": control["case"]["dataset"],
                      "first_observation_equal": inputs_match, "first_expert_noise_equal": noise_matches,
                      "native": {key: control["score"][key] for key in METRICS},
                      "calibrated": {key: phase["score"][key] for key in METRICS},
                      "decisions_native": control["frames"], "decisions_calibrated": phase["frames"]})
    reconstructions = len(set(clusters))
    random = np.random.default_rng(20261202)
    bootstrap = random.integers(0, reconstructions, (5000, reconstructions))
    effects = {}
    for metric in METRICS:
        before = np.array([row["native"][metric] for row in cases])
        after = np.array([row["calibrated"][metric] for row in cases])
        if not np.isfinite(before).all() or not np.isfinite(after).all():
            raise ValueError(f"Nonfinite official HUGSIM metric {metric}")
        change = after - before
        effects[metric] = {"native": float(before.mean()), "calibrated": float(after.mean()),
                           "change": paired_estimator(change, clusters, bootstrap),
                           "improved": int(np.sum(change > 1e-12)), "degraded": int(np.sum(change < -1e-12))}
    summary = {"status": "accepted", "scenarios": len(cases), "reconstructions": reconstructions,
               "dataset_counts": dict(Counter(case["dataset"] for case in cases)),
               "first_observation_equal": sum(case["first_observation_equal"] for case in cases),
               "first_expert_noise_equal": sum(case["first_expert_noise_equal"] for case in cases),
               "native_source": base_source, "calibrated_source": calibrated_source,
               "bootstrap": "5000 paired reconstruction-cluster resamples, scenario-weighted",
               "metrics": effects, "cases": cases}
    destination.mkdir(parents=True, exist_ok=True)
    save(destination / "calibration-hugsim-summary.json", summary)
    print(json.dumps({"n": len(cases), "primary": effects["hdscore"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("calibrated", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(ROOT / "results/calibration"):
        parser.error("Use a task-local calibration results directory")
    run(args.native, args.calibrated, args.output)
