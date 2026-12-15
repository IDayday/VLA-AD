"""Score and summarize the frozen TRAIN direction menu with native NAVSIM metrics."""

import argparse
from pathlib import Path
import subprocess
import sys

import numpy as np

from alpasim_contract import digest, read, write
from direction_probe import local, save_npz, shape_stats
from direction_probe_geometry import AXES, LEVELS, candidate_names
from features_data import TASK


PROTOCOLS = {"v1": "score", "v2": "score_no_ec"}
PANELS = ("control", "geometry")


def prepared(path):
    path = local(path).resolve(strict=True)
    receipt = read(path / "complete.json")
    if (receipt["status"], receipt["split"]) != ("complete", "TRAIN") or not all(
            digest(path / name) == checksum for name, checksum in receipt["files_sha256"].items()):
        raise ValueError("Expected immutable completed TRAIN direction menus")
    return path, receipt


def score(args):
    path, _ = prepared(args.input)
    output = local(args.output)
    command = [sys.executable, "-B", str(TASK / "src/score_candidates.py"), "--protocol", args.protocol,
               "--split", "TRAIN", "--input", str(path / "menus.npz"), "--output", str(output),
               "--workers", str(args.workers), "--batch-size", "64", "--verify-per-scene", str(len(candidate_names()))]
    subprocess.run(command, check=True)


def check_scores(path, protocol, receipt, tokens, ids):
    path = local(path).resolve(strict=True)
    info = read(path / "complete.json")
    if (info["protocol"], info["split"], info["scenes"], info["candidates_per_scene"], info["verified"]) != (
            protocol, "TRAIN", len(tokens), ids.shape[1], ids.size) or info["input_sha256"] != receipt["files_sha256"]["menus.npz"]:
        raise ValueError(f"Scorer receipt does not cover every planned singleton: {path}")
    if info["source_sha256"] != receipt["bindings_sha256"][str(TASK / "src/score_candidates.py")]:
        raise ValueError(f"Scorer implementation changed after candidate preparation: {path}")
    for name, checksum in info["files_sha256"].items():
        if digest(path / name) != checksum:
            raise ValueError(f"Changed frozen score artifact at {path / name}")
    if (not np.array_equal(np.load(path / "tokens.npy", allow_pickle=False), tokens)
            or not np.array_equal(np.load(path / "candidate_ids.npy", allow_pickle=False), ids)
            or max(info["max_error_by_metric"].values()) >= 1e-6):
        raise ValueError(f"Candidate identity or singleton parity failed: {path}")
    return info, np.load(path / "metrics.npy", allow_pickle=False)


def cluster_weights(sessions, count, seed):
    """Apply the same positive multiplier to all endpoint appearances of a given session."""
    labels, inverse = np.unique(sessions, return_inverse=True)
    blocks = inverse.reshape(-1, 4)
    rng = np.random.default_rng(seed)
    draws = rng.exponential(1, size=(count, len(labels)))
    weights = draws[:, blocks].prod(axis=-1)
    return weights / weights.sum(axis=1, keepdims=True)


def clustered_contrast(values, weights):
    block_average = np.asarray(values).reshape(-1, 4).mean(axis=1)
    estimate = weights @ block_average
    return {"mean_pp": float(block_average.mean()*100),
            "session_weighted_p025_p975_pp": (np.quantile(estimate, [.025, .975])*100).tolist()}


def advance(score_values, full_values, names, arrays, weights, material):
    base = score_values[:, 0]
    metrics = {"nominal_mean_pp": float(base.mean()*100), "panels": {}}
    detailed = {"nominal": base}
    for panel_index, panel in enumerate(PANELS):
        start = 1 + panel_index * 20
        candidate = score_values[:, start:start+20].reshape(-1, 5, 4)
        indices = np.arange(start, start+20).reshape(5, 4)
        poses = arrays["poses"][:, indices]
        geometry = arrays["geometry_distance"][:, indices]
        controls = arrays["control_distance"][:, indices]
        lengths = arrays["length_m"][:, indices]
        oracle_inputs = np.concatenate((np.broadcast_to(base[:, None, None], (len(base), 5, 1)), candidate), axis=2)
        chosen = oracle_inputs.argmax(axis=2)
        best_ids = np.concatenate((np.zeros((5, 1), dtype=int), indices), axis=1)[np.arange(5), chosen]
        gains = oracle_inputs.max(axis=2) - base[:, None]
        detailed[f"{panel}_gain"] = gains
        detailed[f"{panel}_zero_gain"] = gains <= 1e-12
        detailed[f"{panel}_candidate_scores"] = candidate
        detailed[f"{panel}_oracle_candidate_ids"] = names[best_ids]
        picked_components = np.stack([full_values[np.arange(len(base)), best_ids[:, j]] for j in range(len(AXES))], axis=1)
        values = {"axes": {}, "vision_minus": {}}
        for j, axis in enumerate(AXES):
            steps = candidate[:, j] - base[:, None]
            values["axes"][axis] = {
                "oracle_gain_pp": float(gains[:, j].mean()*100), "zero_gain_fraction": float((gains[:, j] <= 1e-12).mean()),
                "material_gain_fraction": float((gains[:, j] >= material).mean()),
                "mean_gain_by_signed_step_pp": (steps.mean(0)*100).tolist(),
                "oracle_choice_counts": np.bincount(chosen[:, j], minlength=5).tolist(),
                "nonzero_distinct_pose_count_average": float(np.mean([len(np.unique(row.reshape(4, -1), axis=0))
                    for row in poses[:, j][(geometry[:, j] > 1e-7).all(axis=1)]])) if (geometry[:, j] > 1e-7).all(axis=1).any() else 0.0,
                "control_norm": shape_stats(controls[:, j]), "trajectory_norm": shape_stats(geometry[:, j]),
                "length_change_m": shape_stats(lengths[:, j] - arrays["length_m"][:, :1]),
                "waypoint_xy_rms_m": shape_stats(arrays["xy_rms_m"][:, indices[j]]),
                "yaw_delta_max_rad": shape_stats(arrays["yaw_max_rad"][:, indices[j]]),
                "curvature_peak_per_m": shape_stats(np.abs(arrays["physical_curvature"][:, indices[j]]).max(axis=-1)),
                "speed_clip_scene_candidate_fraction": float((arrays["speed_low_clip"][:, indices[j]] | arrays["speed_high_clip"][:, indices[j]]).any(axis=-1).mean()),
                "yaw_clip_scene_candidate_fraction": float(arrays["yaw_clip"][:, indices[j]].any(axis=-1).mean()),
                "oracle_component_delta_pp": ((picked_components[:, j] - full_values[:, 0]).mean(axis=0)*100).tolist(),
            }
            if j:
                values["vision_minus"][axis] = clustered_contrast(gains[:, 0] - gains[:, j], weights)
        controls_max = gains[:, 1:].max(axis=1)
        values["vision_minus"]["best_control_per_scene_exploratory_extra_budget"] = clustered_contrast(gains[:, 0] - controls_max, weights)
        metrics["panels"][panel] = values
    return metrics, detailed


def summarize(args):
    path, receipt = prepared(args.input)
    output = local(args.output, prefix="records")
    with np.load(path / "menus.npz", allow_pickle=False) as menu:
        tokens, ids, poses = (menu[key] for key in ("tokens", "candidate_ids", "poses"))
    with np.load(path / "cohort.npz", allow_pickle=False) as cohort:
        sessions = cohort["sessions"]
        if not np.array_equal(tokens, cohort["tokens"]) or not np.array_equal(poses[:, 0], cohort["p"]):
            raise ValueError("Baseline candidates must be the original singleton predictions")
    with np.load(path / "geometry.npz", allow_pickle=False) as archive:
        geometry = {key: archive[key] for key in archive.files}
    geometry["poses"] = poses
    names = candidate_names()
    if not np.array_equal(ids, np.broadcast_to(names, ids.shape)) or len(sessions) != len(tokens):
        raise ValueError("Unrecognized candidate axes or missing scene sessions")
    weights = cluster_weights(sessions, receipt["config"]["bootstrap_draws"], receipt["config"]["seed"])
    result = {"split": "TRAIN", "scenes": len(tokens), "pairs": receipt["pairs"], "study_design": "unseen TRAIN sessions only",
              "condition_axes": AXES, "signed_steps": LEVELS.tolist(), "candidate_ids": names.tolist(),
              "oracle_scope": "retrospective attainable gains on the offered menu",
              "mechanism_fit_and_matching": {key: receipt[key] for key in ("population", "bit_replay", "within_pair_speed_m_s", "within_pair_state_distance",
                  "cross_pair_speed_m_s", "cross_pair_historical_curvature_per_m", "cross_pair_nominal_control_scaled_rms",
                  "cross_pair_nominal_plan_xy_rms_m", "cross_pair_nominal_plan_yaw_max_rad", "cross_pair_nominal_mean_curvature_per_m",
                  "conditional_fallback_tier_counts", "conditional_neighbor_speed_gap_m_s",
                  "conditional_neighbor_history_curvature_gap_per_m", "control_spread_max", "geometry_spread_max", "feasibility_radius",
                  "degenerate_scenes", "unshrunk_scenes")}, "protocols": {}}
    per_scene = {"tokens": tokens, "sessions": sessions}
    for protocol, sources in (("v1", args.v1), ("v2", args.v2)):
        info, values = check_scores(sources, protocol, receipt, tokens, ids)
        main = info["metric_names"].index(PROTOCOLS[protocol])
        report, detail = advance(values[..., main], values, names, geometry, weights, receipt["config"]["material_gain"])
        report.update({"score_field": PROTOCOLS[protocol], "metric_names": info["metric_names"],
                       "score_receipt_sha256": digest(sources / "complete.json"),
                       "all_verified": info["verified"], "max_singleton_delta": max(info["max_error_by_metric"].values()),
                       "timing": {key: info[key] for key in ("elapsed_s", "cache_worker_s", "batch_worker_s", "singleton_worker_s")}})
        result["protocols"][protocol] = report
        per_scene.update({f"{protocol}_{key}": val for key, val in detail.items()})
    output.mkdir(exist_ok=False, parents=True)
    save_npz(output / "scene-results.npz", **per_scene)
    result["per_scene_sha256"] = digest(output / "scene-results.npz")
    write(output / "summary.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_subparsers(dest="operation", required=True)
    run = options.add_parser("score")
    run.add_argument("--input", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--protocol", choices=PROTOCOLS, required=True)
    run.add_argument("--workers", type=int, default=1)
    report = options.add_parser("summarize")
    report.add_argument("--input", type=Path, required=True)
    report.add_argument("--v1", type=Path, required=True)
    report.add_argument("--v2", type=Path, required=True)
    report.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    (score if args.operation == "score" else summarize)(args)
