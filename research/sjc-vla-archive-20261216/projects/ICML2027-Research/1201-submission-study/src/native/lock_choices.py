"""Freeze score-independent selectors on new NAVTEST candidates before the official score stage."""

import argparse
from pathlib import Path

import joblib
import numpy as np

from archive_audit import ROOT, fingerprint, read_json, sha256, write_json
from freeze_navtest import frames
from sparse_dev import inputs


def ego_history(query):
    index = query["frame_index"]
    rows = frames(query["raw_path"])[index-3:index+1]
    position = np.asarray([r["ego2global_translation"][:2] for r in rows])
    w, x, y, z = np.asarray([r["ego2global_rotation"] for r in rows]).T
    yaw = np.arctan2(2 * (w*z + x*y), 1 - 2*(y*y+z*z))
    yaw0 = yaw[-1]
    c, s = np.cos(yaw0), np.sin(yaw0)
    local = (position - position[-1]) @ np.asarray([[c, -s], [s, c]])
    relative = np.arctan2(np.sin(yaw-yaw0), np.cos(yaw-yaw0))
    history = np.column_stack((local, relative, [row["ego_dynamic_state"] for row in rows]))
    return list(rows[-1]["driving_command"]) + history.ravel().tolist()


def lock(args):
    source = read_json(args.manifest)
    source_sha = sha256(args.manifest)
    tokens, city_drives, paths, history = [], [], [], {}
    proof = {}
    for case in source["cases"]:
        token = case["query"]["token"]
        receipt = args.inference / f"{token}.json"
        record = read_json(receipt)
        if record["token"] != token or record["manifest_sha256"] != source_sha:
            raise ValueError(f"Inference receipt mismatch {receipt}")
        proposals = record["actions"]
        if len(proposals) != 10 or [x["candidate_index"] for x in proposals] != list(range(10)):
            raise ValueError(f"Incomplete and/or unordered native menu {token}")
        paths.append([p["submitted_trajectory"] for p in proposals])
        tokens.append(token)
        city_drives.append(case["session"])
        history[token] = ego_history(case["query"])
        proof[token] = sha256(receipt)
    as_array = np.asarray(paths, dtype=np.float32)
    if not np.isfinite(as_array).all():
        raise ValueError("Nonfinite proposal inputs")
    panel = {"token": tokens, "drive": city_drives, "trajectory": as_array}
    rich, ade, endpoint = inputs(panel, history, 0)
    predictors = joblib.load(args.models)
    n, k, f = rich.shape
    methods = {"original_first_rl": np.zeros(n, dtype=int), "fixed_second_rl_draw": np.ones(n, dtype=int),
               "geometric_medoid": ade.mean(2).argmin(1), "longest_endpoint": endpoint.argmax(1)}
    for name, model in predictors.items():
        score = model.predict(rich.reshape(n*k, f)).reshape(n, k)
        methods[name] = score.argmax(1)
    path = args.output / "policy-selection-lock.json"
    packet = {"manifest_sha256": source_sha, "model_binding": fingerprint(args.models),
              "code": fingerprint(Path(__file__)), "prediction_sha256": proof,
              "note": "Fixed second RL is the index-1 draw from the new seed stream; no old slot score chooses these seeds.",
              "n_anchors": n, "score_files_opened": False, "tokens": tokens,
              "choices": {tag: index.tolist() for tag, index in methods.items()}}
    if path.exists() and read_json(path) != packet:
        raise ValueError("Existing frozen lock differs")
    write_json(path, packet)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest", type=Path)
    cli.add_argument("inference", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--models", type=Path, default=ROOT / "results/native/sparse-dev/models.joblib")
    args = cli.parse_args()
    if (ROOT / "results/native") not in args.output.resolve().parents:
        cli.error("Output must stay within results/native")
    lock(args)
