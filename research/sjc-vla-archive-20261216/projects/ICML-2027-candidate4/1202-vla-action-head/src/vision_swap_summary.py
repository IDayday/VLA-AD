"""Compute matched endpoint effects for visual and observed-state interventions."""
import argparse
import csv
from pathlib import Path

import numpy as np

from features_data import read_json
from features_pack import sha, write_json
from vision_swap import CONDITIONS, TASK, runtime_path


SCORE_FIELDS = ("no_at_fault_collisions", "drivable_area_compliance")
CONTROLS = {
    "vision_fixed_receiver_ego": ((0, 2), (1, 3)),
    "ego_fixed_receiver_vision": ((0, 2), (3, 1)),
    "both_inputs_swapped": ((0, 2), (2, 0)),
    "vision_shared_mean_ego": ((4, 5), (5, 4)),
}
MEAN_THRESHOLD = 0.02


def ordered(arr, columns):
    return np.stack([arr[:, side, :, column] for side, column in enumerate(columns)], axis=1)


def effect(own, swapped, threshold=MEAN_THRESHOLD):
    delta = own - swapped
    return {
        "pairs": len(delta), "factual_or_receiver_vision_score": float(own.mean() * 100),
        "other_vision_or_ego_score": float(swapped.mean() * 100),
        "delta_score_points": float(delta.mean() * 100),
        "both_receiver_better_fraction": float((delta.min(1) > 1e-12).mean()),
        "both_receiver_better_at_least_2pt_fraction": float((delta.min(1) >= threshold - 1e-12).mean()),
        "both_donor_better_at_least_2pt_fraction": float((delta.max(1) <= -threshold + 1e-12).mean()),
        "endpoint_improved_fraction": float((delta > 1e-12).mean()),
        "endpoint_harmed_fraction": float((delta < -1e-12).mean()),
        "endpoint_tied_fraction": float((abs(delta) <= 1e-12).mean()),
    }


def movement(own, other):
    delta = own.astype(np.float64) - other
    heading = np.arctan2(np.sin(delta[..., 2]), np.cos(delta[..., 2]))
    return {
        "mean_waypoint_xy_shift_m": float(np.linalg.norm(delta[..., :2], axis=-1).mean()),
        "mean_abs_waypoint_yaw_shift_rad": float(abs(heading).mean()),
        "mean_endpoint_xy_shift_m": float(np.linalg.norm(delta[..., -1, :2], axis=-1).mean()),
        "signed_mean_end_forward_delta_m": float(delta[..., -1, 0].mean()),
        "signed_mean_end_left_delta_m": float(delta[..., -1, 1].mean()),
    }


def bound_scores(root, version, menus_sha, tokens, ids):
    folder = root / version
    proof = read_json(folder / "complete.json")
    if (proof["protocol"] != version or proof["split"] != "TUNE" or proof["input_sha256"] != menus_sha
            or proof["scenes"] != len(tokens) or proof["candidates_per_scene"] != ids.shape[1]
            or proof["verified"] < len(tokens)
            or max(proof["max_error_by_metric"].values()) >= proof["parity_tolerance"]):
        raise ValueError(f"Expected verified official input identity for {version}")
    for name, expected in proof["files_sha256"].items():
        if sha(folder / name) != expected:
            raise ValueError(f"Official score files changed: {folder / name}")
    for name, expected in (("tokens", tokens), ("candidate_ids", ids)):
        if not np.array_equal(np.load(folder / f"{name}.npy", allow_pickle=False), expected):
            raise ValueError(f"Official score axis identity changed: {version}/{name}")
    values = np.load(folder / "metrics.npy", allow_pickle=False)
    if not np.isfinite(values).all():
        raise ValueError("Missing or invalid outcome cells")
    return values, proof


def actual_reuse_audit(old, models, rows, own_tokens, candidate_pose, score_blocks):
    old = old.resolve()
    if not (old / "menus.npz").is_file():
        return None
    with np.load(old / "menus.npz", allow_pickle=False) as source:
        tokens, menus = source["tokens"], source["poses"]
        if not np.array_equal(tokens[:len(own_tokens)], own_tokens):
            raise ValueError("Actual-command probe uses another TUNE panel")
        by_model = read_json(old / "design.json")["models"]
        exact = {}
        for m, model in enumerate(models):
            if model not in by_model:
                continue
            begin = by_model.index(model) * 2
            expected = menus[:len(own_tokens), begin:begin + 2].reshape(-1, 2, 2, 8, 3)
            actual = candidate_pose[:, :, m, [0, 2]]
            exact[model] = {"factual_pair_menus_equal": bool(np.array_equal(expected, actual))}
    for version, current in score_blocks.items():
        receipt = old / version / "complete.json"
        if not receipt.is_file():
            continue
        proof = read_json(receipt)
        if (proof["input_sha256"] != sha(old / "menus.npz") or proof["split"] != "TUNE"
                or sha(old / version / "metrics.npy") != proof["files_sha256"]["metrics.npy"]
                or not np.array_equal(np.load(old / version / "tokens.npy", allow_pickle=False)[:len(own_tokens)], own_tokens)):
            raise ValueError(f"Earlier score linkage changed at {receipt}")
        values = np.load(old / version / "metrics.npy", mmap_mode="r", allow_pickle=False)[:len(own_tokens)]
        values = values.reshape(rows, 2, len(by_model), 2, -1)
        for m, model in enumerate(models):
            if model in exact and exact[model]["factual_pair_menus_equal"]:
                delta = current[:, :, m, [0, 2]] - values[:, :, by_model.index(model)]
                exact[model][f"earlier_factual_scores_{version}_max_abs_delta"] = float(abs(delta).max())
    return exact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--actual-command-root", type=Path, default=TASK / "results/command-swap-pilot")
    parser.add_argument("--matched-model", default="matched-s1")
    parser.add_argument("--within-model", default="within-s1")
    args = parser.parse_args()
    root = runtime_path(args.root)
    proof = read_json(root / "prediction.json")
    if proof["status"] != "PASS_FACTUAL_PARITY" or sha(root / "menus.npz") != proof["menus_sha256"]:
        raise ValueError("Expected validated TUNE predictions")
    with np.load(root / "pair-data.npz", allow_pickle=False) as raw:
        tokens, sessions = raw["tokens"], raw["sessions"]
        models = list(map(str, raw["models"]))
        if tuple(raw["conditions"]) != CONDITIONS:
            raise ValueError("Unexpected observation interventions")
    n, m = len(tokens), len(models)
    with np.load(root / "menus.npz", allow_pickle=False) as menus:
        ids = menus["candidate_ids"]
        xyz = menus["poses"].reshape(n, 2, m, 6, 8, 3)
        if not np.array_equal(tokens.ravel(), menus["tokens"]):
            raise ValueError("Scored endpoints differ from frozen pairs")
    results, receipts, effects, by_protocol_values = {}, {}, {}, {}
    rows = []
    for version, field in (("v1", "score"), ("v2", "score_no_ec")):
        values, receipt = bound_scores(root, version, proof["menus_sha256"], tokens.ravel(), ids)
        receipts[version] = {key: receipt[key] for key in ("verified", "max_error_by_metric", "elapsed_s")}
        values = values.reshape(n, 2, m, 6, -1)
        by_protocol_values[version] = values
        names = receipt["metric_names"]
        score_index = names.index(field)
        results[version], effects[version] = {}, {}
        for k, (own, swapped) in CONTROLS.items():
            original, changed = ordered(values, own), ordered(values, swapped)
            results[version][k], effects[version][k] = {}, (original[..., score_index], changed[..., score_index])
            for i, label in enumerate(models):
                native_scores, other_scores = original[:, :, i], changed[:, :, i]
                row = effect(native_scores[:, :, score_index], other_scores[:, :, score_index])
                row["physical_shift"] = movement(ordered(xyz, own)[:, :, i], ordered(xyz, swapped)[:, :, i])
                row["safety"] = {
                    f: effect(native_scores[:, :, names.index(f)], other_scores[:, :, names.index(f)])
                    for f in SCORE_FIELDS
                }
                row["components_delta_points"] = {
                    field: float((native_scores[..., j] - other_scores[..., j]).mean() * 100)
                    for j, field in enumerate(names)
                }
                results[version][k][label] = row
                for pair, side in np.ndindex(n, 2):
                    rows.append({
                        "protocol": version, "label": label, "control": k, "pair": pair, "side": side,
                        "receiving_token": tokens[pair, side], "donor_token": tokens[pair, 1 - side],
                        "receiving_session": sessions[pair, side],
                        "receiver_score": float(native_scores[pair, side, score_index]),
                        "intervention_score": float(other_scores[pair, side, score_index]),
                        **{f + "_delta": float(native_scores[pair, side, names.index(f)] - other_scores[pair, side, names.index(f)])
                           for f in SCORE_FIELDS},
                    })
    results["equal_v1_v2_weight"] = {}
    deltas = {}
    for operation in CONTROLS:
        own1, swap1 = effects["v1"][operation]
        own2, swap2 = effects["v2"][operation]
        original, other = (own1 + own2) * .5, (swap1 + swap2) * .5
        deltas[operation] = original - other
        results["equal_v1_v2_weight"][operation] = {
            label: effect(original[..., i], other[..., i]) for i, label in enumerate(models)
        }
    interaction = (deltas["vision_fixed_receiver_ego"] + deltas["ego_fixed_receiver_vision"]
                   - deltas["both_inputs_swapped"])
    results["equal_v1_v2_vision_by_ego_interaction_points"] = {
        label: float(interaction[..., i].mean() * 100) for i, label in enumerate(models)
    }
    results["matched_minus_within"] = {}
    if args.matched_model in models and args.within_model in models:
        m1, m2 = models.index(args.matched_model), models.index(args.within_model)
        for operation, values in deltas.items():
            matched, within = values[..., m1], values[..., m2]
            receiver = (effects["v1"][operation][0] + effects["v2"][operation][0]) * .5
            results["matched_minus_within"][operation] = {
                "pairs": n, "mean_intervention_effect_delta_points": float((matched - within).mean() * 100),
                "mean_receiver_vision_or_factual_score_delta_points": float((receiver[..., m1] - receiver[..., m2]).mean() * 100),
                "both_receiver_better_at_least_2pt_fraction_delta": float(
                    (matched.min(1) >= .02 - 1e-12).mean() - (within.min(1) >= .02 - 1e-12).mean()),
            }

    path = root / "endpoint-deltas.csv"
    with path.open("x", encoding="utf-8") as handle:
        csv_out = csv.DictWriter(handle, fieldnames=list(rows[0]))
        csv_out.writeheader()
        csv_out.writerows(rows)
    write_json(root / "summary.json", {
        "pairs": n, "endpoints": n * 2, "official_scoring": receipts,
        "prediction_receipt_sha256": sha(root / "prediction.json"),
        "actual_command_score_reaudit": actual_reuse_audit(args.actual_command_root, models, n,
                                                         tokens.ravel(), xyz, by_protocol_values),
        "endpoint_csv_sha256": sha(path), "metrics": results,
    })


if __name__ == "__main__":
    main()
