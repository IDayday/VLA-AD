"""Audit native NAVSIM menus using the archived, slot-aligned single-trajectory scores."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT.parent / "1130-idea-pilot"
sys.path.insert(0, str(PILOT / "src"))
from build_candidate_bank import METRICS, fingerprint, read_json, sha256, write_json


EPS = 1e-10
BASELINE = 3
QWEN_COLUMNS = [f"qwen-{head}-{seed}" for head in ("il", "rl") for seed in range(3)]


def drive(log):
    return log.rsplit("_", 2)[0]


def archive(split):
    bank = PILOT / "inputs/candidate-bank"
    candidates_path = bank / "candidates" / split / "manifest.json"
    scores_path = bank / "scores" / split / "manifest.json"
    candidates, scores = (read_json(path) for path in (candidates_path, scores_path))
    assert candidates["full"] and scores["full"] and candidates["shards"].keys() == scores["shards"].keys()
    result = {key: [] for key in ("token", "drive", "trajectory", "metrics")}
    for shard, metadata in sorted(candidates["shards"].items()):
        source = candidates_path.with_name(f"{shard}.npz")
        truth = scores_path.with_name(f"{shard}.npz")
        assert sha256(source) == metadata["sha256"] and sha256(truth) == scores["shards"][shard]["sha256"]
        with np.load(source) as p, np.load(truth) as y:
            for field in ("token", "heads", "seeds"):
                assert np.array_equal(p[field], y[field])
            size = len(p["token"])
            result["token"].append(p["token"].astype(str))
            result["drive"].append(np.array([drive(log) for log in p["log_name"].astype(str)]))
            result["trajectory"].append(p["trajectory"].reshape(size, 6, 8, 3))
            result["metrics"].append(np.stack([y[key] for key in METRICS], axis=-1).reshape(size, 6, -1))
    result = {key: np.concatenate(value) for key, value in result.items()}
    assert len(set(result["token"])) == len(result["token"]) == candidates["scenes"] == scores["scenes"]
    result["source"] = [fingerprint(path) for path in (candidates_path, scores_path)]
    return result


def legacy_navtest():
    root = PILOT / "results/qwen-navtest-lockbox"
    path = root / "lockbox.npz"
    coverage = read_json(root / "coverage.json")
    assert sha256(path) == coverage["npz_sha256"]
    records = {}
    for score_path in sorted((root / "scores").glob("*/*.json")):
        row = read_json(score_path)
        assert row["token"] not in records
        records[row["token"]] = row
    with np.load(path) as archive:
        assert archive["valid"].all() and len(archive["token"]) == len(records)
        metrics = np.array([
            [[[item[metric] for metric in METRICS] for item in records[token]["branches"][branch]]
             for branch in archive["branch"]]
            for token in archive["token"]
        ])
        for i, token in enumerate(archive["token"]):
            for branch in archive["branch"]:
                rows = records[token]["branches"][branch]
                assert [r["seed"] for r in rows] == archive["action_seed"][i].tolist()
        assert np.array_equal(metrics[..., 0], archive["scores_0_1"])
        return {"token": archive["token"], "drive": archive["session"], "trajectory": archive["trajectories"],
                "metrics": metrics, "source": [fingerprint(path), fingerprint(root / "coverage.json")]}


def legacy_tune():
    root = PILOT / "results/navsim-native-bank"
    with np.load(root / "tune-bank.npz") as p, np.load(root / "official-components.npz") as y:
        for key in ("token", "session", "action_seed"):
            assert np.array_equal(p[key], y[key])
        assert tuple(y["metric"]) == METRICS and p["valid"].all()
        assert np.array_equal(p["scores_0_1"], y["values_0_1"][..., 0])
        return {"token": p["token"], "drive": p["session"], "trajectory": p["trajectories"],
                "metrics": y["values_0_1"], "source": [fingerprint(root / name)
                   for name in ("tune-bank.npz", "official-components.npz")]}


def menu_summary(panel, names, fixed, indices=None):
    p, m = panel["trajectory"], panel["metrics"]
    if indices is not None:
        p, m = p[:, indices], m[:, indices]
    n, k = p.shape[:2]
    assert p.shape == (n, k, 8, 3) and m.shape == (n, k, len(METRICS)) and len(names) == k
    assert np.isfinite(p).all() and np.isfinite(m).all()
    ordered_pairs = np.triu_indices(k, 1)
    score, nc, dac, ep, ttc, comfort, direction = np.moveaxis(m, -1, 0)
    oracle = score.max(1)
    base = score[:, fixed]
    distances = np.linalg.norm(p[:, :, None, :, :2] - p[:, None, :, :, :2], axis=-1).mean(-1)
    medoid = distances.mean(2).argmin(1)
    progress_max = np.hypot(p[:, :, -1, 0], p[:, :, -1, 1]).argmax(1)
    pick = np.arange(n)
    safe = nc == 1
    any_safe = safe.any(1)
    differing_components = {field: int((np.ptp(m[:, :, i], axis=1) > EPS).sum())
                           for i, field in enumerate(METRICS)}
    pair_bit_differences = (safe[:, ordered_pairs[0]] != safe[:, ordered_pairs[1]])
    span = distances.max((1, 2))
    exact_pair_duplicates = (p[:, ordered_pairs[0]] == p[:, ordered_pairs[1]]).all((-1, -2))

    def selector(slot):
        chosen, compared = score[pick, slot], nc[pick, slot]
        return {"pdms": float(100 * chosen.mean()), "mean_delta_vs_fixed": float(100 * (chosen - base).mean()),
                "n_improved": int((chosen > base + EPS).sum()), "n_harmed": int((chosen < base - EPS).sum()),
                "n_worse_nc": int((compared < nc[:, fixed] - EPS).sum()),
                "n_better_nc": int((compared > nc[:, fixed] + EPS).sum()),
                "n_nc_below_one": int((compared < 1).sum())}

    return {"n": n, "n_drives": len(set(panel["drive"])), "k": k,
            "fixed_candidates": {name: selector(i) for i, name in enumerate(names)},
            "fixed_reference": names[fixed],
            "uniform_pdms": float(100 * score.mean()),
            "uniform_expected_fraction_nc_below_one": float((~safe).mean()),
            "medoid": selector(medoid), "max_endpoint": selector(progress_max),
            "oracle": selector(score.argmax(1)),
            "oracle_headroom_at_least_0_5pp": int((oracle - base >= 0.005 - EPS).sum()),
            "oracle_headroom_at_least_1pp": int((oracle - base >= 0.01 - EPS).sum()),
            "oracle_headroom_at_least_5pp": int((oracle - base >= 0.05 - EPS).sum()),
            "collision_bit_can_change": int((any_safe & ~safe.all(1)).sum()),
            "fixed_collision_avoidable": int((~safe[:, fixed] & any_safe).sum()),
            "any_collision_deduction": int((~safe).any(1).sum()),
            "all_collision_deduction": int((~safe).all(1).sum()),
            "different_official_components": differing_components,
            "progress_span_at_least_5pp": int((np.ptp(ep, axis=1) >= 0.05 - EPS).sum()),
            "progress_span_at_least_10pp": int((np.ptp(ep, axis=1) >= 0.10 - EPS).sum()),
            "different_collision_bit_pairs": int(pair_bit_differences.sum()),
            "total_pairs": int(pair_bit_differences.size),
            "exact_submitted_duplicate_pairs": int(exact_pair_duplicates.sum()),
            "scene_span_ade_quantiles_m": dict(zip(("p50", "p90", "p99"), np.quantile(span, (.50, .90, .99)).tolist())),
            "n_scene_span_ade_at_least_1m": int((span >= 1).sum()),
            "n_scene_span_ade_at_least_2m": int((span >= 2).sum()),
            "n_scene_span_ade_at_least_4m": int((span >= 4).sum())}


def flat(panel):
    entries = dict(panel)
    n = len(panel["token"])
    entries["trajectory"] = panel["trajectory"].reshape(n, -1, 8, 3)
    entries["metrics"] = panel["metrics"].reshape(n, -1, len(METRICS))
    return entries


def audit_archives():
    result = {}
    for split in ("TRAIN", "TUNE"):
        panel = archive(split)
        table = {"source": panel["source"], "menus": {}}
        for name, slots, fixed in (("six", list(range(6)), 3), ("rl", [3, 4, 5], 0),
                                   ("il", [0, 1, 2], 0), ("one_per_head", [0, 3], 1)):
            table["menus"][name] = menu_summary(panel, [QWEN_COLUMNS[i] for i in slots], fixed, indices=slots)
        result[f"QWEN_BATCH1_{split}"] = table
    panel = flat(legacy_navtest())
    names = [f"{branch}-{i}" for branch in ("il_greedy", "rl_greedy", "rl_sampled") for i in range(32)]
    menus = {"all96": (list(range(96)), 32), "rlgreedy32": (list(range(32, 64)), 0),
             "rlsampled32": (list(range(64, 96)), 0), "first_per_branch": ([0, 32, 64], 1),
             "first_three_per_branch": ([0, 1, 2, 32, 33, 34, 64, 65, 66], 3)}
    result["LEGACY_NAVTEST128"] = {"source": panel["source"], "menus": {
        name: menu_summary(panel, [names[i] for i in slots], fixed, indices=slots)
        for name, (slots, fixed) in menus.items()}}
    panel = legacy_tune()
    result["LEGACY_TUNE160"] = {"source": panel["source"], "menus": {
        "rlgreedy16": menu_summary(panel, [f"rl_greedy-{i}" for i in range(16)], 0)}}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/native/archive-audit.json")
    args = parser.parse_args()
    write_json(args.output, audit_archives())
