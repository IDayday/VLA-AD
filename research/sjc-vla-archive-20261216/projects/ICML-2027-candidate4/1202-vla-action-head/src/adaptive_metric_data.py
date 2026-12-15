"""Recover the exact original TRAIN rows, candidate order, and preference directions."""
import json
from pathlib import Path

import numpy as np

from features_data import TASK
from features_pack import sha


MENU = TASK / "manifests/score-clean-4096-512"
LABEL = TASK / "results/clean-labels"
OLD = TASK / "results/physical-preference-feasibility"
THRESHOLD = .15
PROTOCOLS = {"v1": "score", "v2": "score_no_ec"}


def checked(path, digest):
    if sha(path) != digest:
        raise ValueError(f"Changed registered file: {path}")
    return digest


def embed(poses):
    x, y, yaw = np.moveaxis(np.asarray(poses, dtype=np.float64), -1, 0)
    terms = (x / 5, y / 2, 1.5 * np.sin(yaw), 1.5 * (np.cos(yaw) - 1))
    return np.stack(terms, axis=-1).reshape(len(poses), 32) / np.sqrt(8.)


def box():
    distance = 38. * np.arange(1, 9) * .5
    low = np.stack((-distance / 5, -distance / 2, np.full(8, -1.5), np.full(8, -3.)), axis=1)
    high = np.stack((distance / 5, distance / 2, np.full(8, 1.5), np.zeros(8)), axis=1)
    return low.ravel() / np.sqrt(8.), high.ravel() / np.sqrt(8.)


def edges(points, values, winner=False):
    i, j = np.triu_indices(len(values), 1)
    gap = values[i] - values[j]
    keep = np.abs(gap) >= THRESHOLD
    if winner:
        best = int(np.argmax(values))
        keep &= (i == best) | (j == best)
    i, j, gap = i[keep], j[keep], gap[keep]
    left, right = np.where(gap > 0, i, j), np.where(gap > 0, j, i)
    nondegenerate = np.linalg.norm(points[left] - points[right], axis=1) > 1e-9
    return left[nondegenerate], right[nondegenerate], int(np.count_nonzero(~nondegenerate))


def coefficients(points, left, right):
    a, b = points[left], points[right]
    diff = a - b
    length = np.linalg.norm(diff, axis=1)
    if np.any(length <= 1e-9):
        raise ValueError("Degenerate base metric normalization")
    h = diff / length[:, None]
    m = (a * a - b * b) / (2 * length[:, None])
    return h, m


def load_design(limit_pairs=None, k32_scenes=256):
    historical = json.loads((OLD / "summary.json").read_text())
    if (historical["split"], historical["scenes"], historical["threshold"], historical["speed_ceiling_mps"]) != (
            "TRAIN", 2048, THRESHOLD, 38.):
        raise ValueError("Expected the registered original 2,048-scene comparison")
    seed = historical["selection_seed"]
    manifest = json.loads((MENU / "complete.json").read_text())
    official = json.loads((LABEL / "complete.json").read_text())
    sources = {"menu_plan": checked(MENU / "complete.json", official["menu_plan_sha256"]),
               "old_summary": sha(OLD / "summary.json"), "old_rows": sha(OLD / "per-scene.jsonl")}
    for f in ("TRAIN.npz", "BANK.npz"):
        sources[f] = checked(MENU / f, manifest["files_sha256"][f])
    with np.load(MENU / "TRAIN.npz", allow_pickle=False) as file:
        panel = {key: file[key] for key in ("tokens", "sessions", "candidate_ids", "pair_id", "gt")}
    with np.load(MENU / "BANK.npz", allow_pickle=False) as f:
        if f["interval"].item() != .5 or f["poses"].shape != (256, 8, 3):
            raise ValueError("Unexpected clean TRAIN bank")
        points = embed(f["poses"])
    chosen_pairs = np.random.default_rng(seed).choice(np.unique(panel["pair_id"]), 1024, replace=False)
    all_rows = np.flatnonzero(np.isin(panel["pair_id"], chosen_pairs))
    selected_pairs = np.sort(chosen_pairs)
    if limit_pairs is not None:
        selected_pairs = selected_pairs[np.linspace(0, 1023, limit_pairs, dtype=int)]
    actual_rows = np.flatnonzero(np.isin(panel["pair_id"], selected_pairs))
    k32_pairs = selected_pairs[np.linspace(0, len(selected_pairs) - 1, min(len(selected_pairs), k32_scenes // 2), dtype=int)]
    k32 = set(np.flatnonzero(np.isin(panel["pair_id"], k32_pairs)))
    values = {}
    for version, scalar in PROTOCOLS.items():
        key = f"{version}-TRAIN"
        file = LABEL / f"{key}.npy"
        sources[key] = checked(file, official["files_sha256"][file.name])
        proof = official["cohorts"][key]
        if (proof["scenes"], proof["candidates_per_scene"], proof["max_singleton_delta"]) != (4096, 64, 0):
            raise ValueError("Expected original dual native TRAIN64")
        raw = np.load(file, allow_pickle=False, mmap_mode="r")
        values[version] = raw[:, :, proof["metric_names"].index(scalar)]
    old = {}
    with (OLD / "per-scene.jsonl").open() as handle:
        for line in handle:
            row = json.loads(line)
            if row["size"] in (32, 64) and row["method"] in ("v1_all", "v2_all"):
                key = (row["row"], row["method"][:2], row["size"])
                if key in old:
                    raise ValueError("Duplicated original baseline row")
                old[key] = row
    if {key[0] for key in old} != set(all_rows) or len(old) != 4 * 2048:
        raise ValueError("Original row set differs from reconstructed paired sampling")
    jobs = []
    for i in actual_rows:
        order = np.random.default_rng(seed + int(i)).permutation(64)
        token, session = str(panel["tokens"][i]), str(panel["sessions"][i])
        old_fields = {}
        for version in PROTOCOLS:
            for size in (32, 64):
                row = old[int(i), version, size]
                if (row["token"], row["session"], row["pair_id"]) != (token, session, int(panel["pair_id"][i])):
                    raise ValueError("Original row token, session or pair identity changed")
                old_fields[version, size] = (row["edges"], row["slack"], row["certified"])
        jobs.append({"row": int(i), "token": token, "session": session, "pair_id": int(panel["pair_id"][i]),
                     "order": order, "ids": panel["candidate_ids"][i][order],
                     "points": points[panel["candidate_ids"][i][order]], "gt": embed(panel["gt"][i:i + 1])[0],
                     "scores": {v: values[v][i][order] for v in PROTOCOLS}, "old": old_fields,
                     "sizes": (64, 32) if i in k32 else (64,)})
    return jobs, {"selection_seed": seed, "original_scenes": len(all_rows), "original_sessions": historical["sessions"],
                  "sources_sha256": sources, "newly_run_scenes": len(jobs), "k32_scenes": len(k32),
                  "threshold": THRESHOLD, "speed_ceiling_mps": 38.}
