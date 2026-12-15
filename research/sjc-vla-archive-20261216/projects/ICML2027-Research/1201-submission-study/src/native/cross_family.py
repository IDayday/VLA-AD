"""Compare deployed native proposals on the old NAVTEST development board with one scorer."""

import argparse
import json
import os
from pathlib import Path
import pickle
import sys

import numpy as np

from archive_audit import ROOT, PILOT, METRICS, fingerprint, legacy_navtest, menu_summary, read_json, sha256, write_json


WORKSPACE = ROOT.parents[1]
EDGE = WORKSPACE / "Alpamayo/1126-edge-single-85/work/persistent/v023-stock-rig-motion/predictions"
RECOG = Path("/mnt/yehr_workspace/ReCogDrive/ReCogDrive/recogdrive/navsim/exp")
RECOG_SUBMISSIONS = {
    "recogdrive-rl": RECOG / "submission_base_rl_navtest_8gpu/submission.pkl",
    "recogdrive-ft": RECOG / "submission_ft_generated_collision430_navtest_8gpu/submission.pkl",
}
ONEVL = Path("/mnt/yehr_workspace/onevl/OneVL_training/outputs/navsim/ar_controls_eval")
ONEVL_OUTPUTS = {"onevl-d0": ONEVL / "D0/final_navtest/predictions.jsonl",
                 "onevl-m1": ONEVL / "M1-VQA-Answer/dlc-16gpu/final_navtest/predictions.jsonl"}
CASES = PILOT / "inputs/qwen-navtest-lockbox.json"
SELECTION = [("qwen-rl-greedy", 1, 0), ("qwen-il-greedy", 0, 0), ("qwen-rl-sampled", 2, 0)]


def recog_plans(path):
    with path.open("rb") as handle:
        predictions = pickle.load(handle)["predictions"]
    if not isinstance(predictions, list) or len(predictions) != 1:
        raise ValueError(f"Expected one NAVTEST submission table: {path}")
    return predictions[0]


def onevl_plans(path):
    record = read_json(path.with_name("inference_provenance.json"))
    plans = {}
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            key = row["key"]
            if key in plans:
                raise ValueError(f"Duplicate OneVL image lookup {key}")
            plans[key] = row["pre_traj"]
    return plans


def run(output):
    from qwen_runtime import V1Scorer
    from nav_input import load_frames

    v1 = V1Scorer()
    scorer = v1.score_case
    source = legacy_navtest()
    cases = {c["query"]["token"]: c for c in read_json(CASES)["cases"]}
    if set(cases) != set(source["token"]):
        raise ValueError("Development board IDs disagree")
    recog = {name: recog_plans(path) for name, path in RECOG_SUBMISSIONS.items()}
    onevl = {name: onevl_plans(path) for name, path in ONEVL_OUTPUTS.items()}
    names = [s[0] for s in SELECTION] + ["alpamayo-edge-v023"] + list(recog) + list(onevl)
    outcome = {}
    directory = output / "scored"
    binding = output / "source-binding.json"
    identities = {"source": source["source"], "cases": fingerprint(CASES), "code": fingerprint(Path(__file__)),
                  "other_predictions": {name: fingerprint(path) for name, path in
                                         (RECOG_SUBMISSIONS | ONEVL_OUTPUTS).items()},
                  "edge_acceptance": fingerprint(EDGE.parents[3] / "records/v023-stock-rig-motion/persistent-full/ACCEPTED.json"),
                  "slots": names}
    if binding.exists() and read_json(binding) != identities:
        raise ValueError(f"Different prior binding {binding}")
    write_json(binding, identities)
    binding_sha = sha256(binding)
    for i, token in enumerate(source["token"]):
        result_path = directory / f"{token}.json"
        if result_path.exists():
            record = read_json(result_path)
            assert record["binding_sha256"] == binding_sha
            outcome[token] = record
            continue
        case = cases[token]
        p = {name: source["trajectory"][i, branch, index].tolist() for name, branch, index in SELECTION}
        edge_path = EDGE / f"{token}.json"
        edge = read_json(edge_path)
        assert edge["token"] == token and edge["candidate_count"] == 1 and edge["seeds"][0] == 20261121
        p["alpamayo-edge-v023"] = edge["plans"][0]
        for name, table in recog.items():
            row = table[token]
            if row.trajectory_sampling.interval_length != .5 or row.trajectory_sampling.num_poses != 8:
                raise ValueError(f"Unexpected ReCogDrive submission clock {name}/{token}")
            p[name] = np.asarray(row.poses).tolist()
        query = case["query"]
        raw = load_frames(query["raw_path"])[query["frame_index"]]
        if raw["token"] != token or raw["log_name"] != query["log_name"]:
            raise ValueError(f"Raw anchor does not correspond to {token}")
        key = raw["cams"]["CAM_F0"]["data_path"]
        for name, plans in onevl.items():
            if key in plans:
                p[name] = plans[key]
        valid = [name for name in names if name in p and np.asarray(p[name]).shape == (8, 3)
                 and np.isfinite(np.asarray(p[name], dtype=float)).all()]
        rows = scorer(1, {"token": token, "metric_cache": case["scoring"]["cache_v1"]},
                      {"token": token, "candidate_count": 1, "model": "mixed-native", "seeds": valid,
                       "plans": [p[name] for name in valid]}, v1.settings)
        metrics = {r["seed"]: [r[k] for k in METRICS] for r in rows}
        for name, branch, candidate in SELECTION:
            if not np.array_equal(metrics[name], source["metrics"][i, branch, candidate]):
                raise ValueError(f"Archived vs rescored Qwen mismatch for {token}/{name}")
        record = {"token": token, "drive": case["session"], "binding_sha256": binding_sha,
                  "trajectories": {name: p[name] for name in valid}, "metrics": metrics,
                  "edge_source": fingerprint(edge_path),
                  "camera_key": key, "missing": [name for name in names if name not in valid]}
        write_json(result_path, record)
        outcome[token] = record
        if i % 16 == 15:
            print(f"official cross-family rescore {i+1}/{len(cases)}", flush=True)

    def evaluate(indices):
        slots = [names[i] for i in indices]
        selected = [row for row in outcome.values() if set(slots) <= row["metrics"].keys()]
        if not selected:
            raise ValueError("No complete intersection")
        panel = {"token": [r["token"] for r in selected], "drive": [r["drive"] for r in selected],
                 "trajectory": np.asarray([[r["trajectories"][s] for s in slots] for r in selected]),
                 "metrics": np.asarray([[r["metrics"][s] for s in slots] for r in selected])}
        return menu_summary(panel, slots, 0)

    write_json(output / "summary.json", {"binding_sha256": binding_sha, "fixed_reference": names[0],
        "development_only": True, "requested": len(outcome),
        "missing_by_source": {name: sum(name in row["missing"] for row in outcome.values()) for name in names},
        "menus": {"qwen": evaluate([0, 1, 2]), "qwen_edge": evaluate([0, 1, 2, 3]),
                  "one_per_family": evaluate([0, 3, 4, 6]), "all": evaluate(list(range(len(names))))}})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=ROOT / "results/native/cross-family-dev")
    args = cli.parse_args()
    run(args.output)
