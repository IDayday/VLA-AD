"""Compare completed World4Scorer NAVTEST policies against the same-backbone controls."""

import json

import numpy as np
import pandas as pd

from full_eval import RESULTS, summary, verify_lock
from source import OUT as CONTROLS, read, sha
from train import json_file


def scene_scores(folder, result, name):
    path = folder / name / "per-scene.csv.gz"
    metric = result["models"][name]
    if sha(path) != metric["files_sha256"][path.name]:
        raise ValueError(f"Native per-scene payload changed for {name}")
    frame = pd.read_csv(path, dtype={"token": str}, usecols=lambda col: col in {"token", "score", "log_name"})
    if (len(frame) != 12146 or frame["token"].nunique() != len(frame) or not frame["score"].between(0, 1).all()
            or not np.isclose(frame["score"].mean() * 100, metric["value"], atol=1e-8, rtol=0)):
        raise ValueError(f"Native NAVTEST coverage or mean changed for {name}")
    return frame.set_index("token").sort_index()


def receipts(bone, protocol, world_root, controls_root):
    paths = (world_root / f"world4s-full-{bone}-test-{protocol}",
             controls_root / f"edge-full-{bone}-test-{protocol}")
    results = [read(path / "complete.json") for path in paths]
    parent_keys = (read(world_root / "complete.json")["receipts"][protocol]["receipt_sha256"],
                   read(controls_root / "complete.json")["protocols"][protocol]["native_receipt_sha256"])
    for folder, result, expected in zip(paths, results, parent_keys, strict=True):
        if ((result["protocol"], result["split"], result["status"], result["scenes"], result["full_split_covered"])
                != (protocol, "TEST", "complete", 12146, True) or sha(folder / "complete.json") != expected):
            raise ValueError(f"Unverified full NAVTEST receipt at {folder}")
    return paths, results, parent_keys


def compare():
    lock = verify_lock()
    nominee = lock["nomination"]
    bone, method = nominee["bone"], nominee["method"]
    arms = [(method, int(seed)) for seed in nominee["weights_by_seed"]]
    world_root = RESULTS / "TEST" / bone
    controls_root = CONTROLS / "benchmark-v1" / "TEST" / bone
    if read(world_root / "complete.json")["nomination"] != nominee:
        raise ValueError("NAVTEST compares only the internal DESIGN nomination")
    pairing = {}
    sessions = None
    groups = {}
    for protocol in ("v2", "v1"):
        (world, baseline), (a, b), proof = receipts(bone, protocol, world_root, controls_root)
        predictions = [scene_scores(world, a, f"{m}-{seed}") for m, seed in arms]
        chosen = {name: {int(key.rsplit("-", 1)[1]): scene_scores(baseline, b, key) for key in b["models"]
                         if key.rsplit("-", 1)[0] == name} for name in ("bc", "drivor-v1")}
        if protocol == "v2":
            sessions = predictions[0]["log_name"]
            groups = {"source_recordings": sessions.str.rsplit("_", n=2).str[0], "log_segments": sessions}
            if {key: int(labels.nunique()) for key, labels in groups.items()} != {"source_recordings": 44, "log_segments": 136}:
                raise ValueError("Unexpected NAVTEST source recordings or short log segments")
        for rows in (*predictions, *(r for group in chosen.values() for r in group.values())):
            if not rows.index.equals(sessions.index) or (protocol == "v2" and not rows["log_name"].equals(sessions)):
                raise ValueError("Recording-wise bootstrap requires identical native scene identities")
        scores = np.stack([p["score"].to_numpy() for p in predictions], axis=1)
        controls = {name: {seed: f["score"].to_numpy() for seed, f in group.items()} for name, group in chosen.items()}
        pairing[protocol] = {"native_world_sha256": proof[0], "native_controls_sha256": proof[1],
                             "by_resampling_unit": {key: summary(arms, scores, controls, labels.to_numpy())[method]
                                                    for key, labels in groups.items()}}
    output = {"status": "PAIRED_NAVTEST_RECORDING_BOOTSTRAP_COMPLETE", "analysis": "descriptive_after_frozen_evaluation",
              "scenes": len(sessions), "resampling_group_counts": {key: int(labels.nunique()) for key, labels in groups.items()},
              "draws": 10000, "bootstrap_seed": 270994,
              "nomination": nominee, "protocols": pairing}
    json_file(world_root / "paired-controls.json", output)
    return output


if __name__ == "__main__":
    print(json.dumps(compare(), sort_keys=True), flush=True)
