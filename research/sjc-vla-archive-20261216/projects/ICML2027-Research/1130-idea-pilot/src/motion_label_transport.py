"""Transport sampled two-dimensional contact labels from four observed probes."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import monotonic

import numpy as np

from feedback_data import TASK, save_arrays, save_json
from motion_action_range import decelerate
from motion_anchored_menu import retime
from motion_evidence import ci_factory
from native_il_action_menu import localize
from qwen_cohort import digest, read
from world_action_menu import longitudinal_menu
from world_pair_physics import DT, controls_for_native, rollout_ego

OUT = TASK / "results/motion-label-transport"
WORLD = TASK / "results/world-motion"
CASE_ROOT = TASK / "inputs/world-motion"
MANIFEST = CASE_ROOT / "manifest.json"
PLAN = TASK / "notes/motion-label-transport.md"
WORLDS = ("slow", "fast")
GAP_EDGES = np.arange(2.0, 80.01, .5)
LENGTH_EDGES = np.arange(2.0, 9.01, 1.0)
WIDTH_EDGES = np.arange(1.0, 3.01, .5)
GAPS = (GAP_EDGES[:-1] + GAP_EDGES[1:]) / 2
SIZE_SHAPE = len(LENGTH_EDGES) - 1, len(WIDTH_EDGES) - 1
GAP_SHAPE = (*SIZE_SHAPE, len(GAPS))
GAP_CELLS = int(np.prod(GAP_SHAPE))
HALF_GAP_STEP = (GAP_EDGES[1] - GAP_EDGES[0]) / 2
EPS = 1e-9
SAFE, UNKNOWN, HIT = -1, 0, 1
PROBES = ("proceed", "yield45")
IL = ("il_native", "il_alpha_065", "il_alpha_025")
RL = ("rl_native", "rl_alpha_040")
EXTRA = tuple(n for n in range(0, 101, 5) if n not in (25, 45, 75))
DENSE = ("yield75", "yield25", "stop4", *(f"speed{n}" for n in EXTRA))
ACTIONS = (*PROBES, *IL, *RL, *DENSE)
TIMES = np.arange(17) * DT
BUDGETS = (0, 1, 2, 4, 8)
QUERY_POLICIES = ("maximum_split", "fixed_order", "random_order")
VLA_END = len(PROBES) + len(IL) + len(RL)


def rl_paths(case_id, ego):
    raw = read(CASE_ROOT / "rendered" / case_id / "REPEATED_CURRENT.json")
    row, = [x for x in raw["actions"] if x["head"] == "rl"]
    p = np.asarray(row["native_trajectory"], dtype=np.float32)
    if raw["case_id"] != case_id or p.shape != (50, 3):
        raise ValueError("RL current-image candidate identity changed")
    paths = []
    for plan in (p, retime(p)):
        ident = sha256(plan.tobytes() + np.asarray(ego, dtype=np.float64).tobytes()).hexdigest()
        cache = TASK / "results/motion-native/controls" / (ident + ".npz")
        if cache.is_file():
            with np.load(cache, allow_pickle=False) as f:
                if not np.array_equal(f["ego"], ego) or not np.array_equal(f["native"], plan):
                    raise ValueError("Cached RL controller input changed")
                controls = f["u"]
        else:
            controls = controls_for_native(plan, ego, 4.0)
        paths.append(localize(rollout_ego(ego, controls), ego))
    return paths


def collect_inputs():
    """Read action-only IL features, raw RL plans, known ego/speeds, and only the two source probes."""
    roster = read(MANIFEST)["cases"]
    probe_rows = {row["id"]: row for row in read(WORLD / "common-menu.json")["rows"]}
    with np.load(WORLD / "native-il-menu/features.npz", allow_pickle=False) as f:
        il = dict(zip(f["id"].tolist(), f["local_xy_yaw"], strict=True))
    if len(roster) != 195 or set(il) != set(probe_rows) or set(il) != {c["id"] for c in roster}:
        raise ValueError("The common 195-case target roster changed")
    data = []
    for c in roster:
        ident = c["id"]
        known = probe_rows[ident]
        ego = np.asarray(known["ego"], dtype=float)
        controls = longitudinal_menu(ego, 16)
        fixed = [localize(rollout_ego(ego, u), ego) for u in controls]
        dense_controls = [decelerate(ego, f, d) for f, d in ((.75, 2), (.25, 2), (0, 4))]
        dense_controls.extend(decelerate(ego, pc / 100, 2) for pc in EXTRA)
        dense = [localize(rollout_ego(ego, u), ego) for u in dense_controls]
        paths = np.concatenate([fixed, il[ident], rl_paths(ident, ego), dense])
        if paths.shape != (len(ACTIONS), 17, 3) or not np.isfinite(paths).all():
            raise ValueError(f"Incorrect acquired control replay for {ident}")
        labels = np.asarray(known["h4"]["contact"], dtype=bool)
        if labels.shape != (2, 2):
            raise ValueError("Expected four binary source probe labels")
        data.append((ident, c["group"], c["fold"], ego, paths,
                     [c["speed_m_s"][w] for w in WORLDS], np.where(labels, HIT, SAFE)))
    fields = ("id", "group", "fold", "ego", "paths", "speeds", "probes")
    return {k: np.asarray(v) for k, v in zip(fields, zip(*data, strict=True), strict=True)}


def projection_intervals(path, speed, half_length, half_width, tolerance):
    """Intersect four SAT slabs. The unknown centre distance enters each projection linearly."""
    x, y, yaw = path.T
    c, s = np.cos(yaw), np.sin(yaw)
    one, zero = np.ones(len(x)), np.zeros(len(x))
    ux = np.stack((one, zero, c, -s), axis=1)
    uy = np.stack((zero, one, s, c), axis=1)
    rear = (speed * TIMES - x)[:, None] * ux - y[:, None] * uy
    ego = 1.5 * np.abs(ux * c[:, None] + uy * s[:, None]) + .8 * np.abs(-ux * s[:, None] + uy * c[:, None])
    radius = ego[:, :, None] + np.abs(ux)[:, :, None] * half_length + np.abs(uy)[:, :, None] * half_width + tolerance
    a = ux[:, :, None]
    b = rear[:, :, None]
    moving = a != 0
    left = np.divide(-radius - b, a, out=np.zeros_like(radius), where=moving)
    right = np.divide(radius - b, a, out=np.zeros_like(radius), where=moving)
    lower = np.max(np.where(moving, np.minimum(left, right), -np.inf), axis=1)
    upper = np.min(np.where(moving, np.maximum(left, right), np.inf), axis=1)
    valid = (lower <= upper) & ~np.any((~moving) & (np.abs(b) > radius), axis=1)
    return lower, upper, valid


def contact_possible(path, speed, half_l, half_w, tolerance):
    low, high, ok = projection_intervals(path, speed, half_l, half_w, tolerance)
    # Each interval marks one range of ordered centre cells. Prefix sums implement a union over all 17 samples.
    size = np.broadcast_to(np.arange(len(half_l))[None], low.shape)[ok]
    begin = np.searchsorted(GAPS, low[ok], side="left")
    end = np.searchsorted(GAPS, high[ok], side="right")
    changes = np.zeros((len(half_l), len(GAPS) + 1), dtype=np.int16)
    np.add.at(changes, (size, begin), 1)
    np.add.at(changes, (size, end), -1)
    return np.cumsum(changes[:, :-1], axis=1) > 0


def grid_class(path, speed):
    inner_l, inner_w = np.meshgrid(LENGTH_EDGES[:-1] / 2 - HALF_GAP_STEP, WIDTH_EDGES[:-1] / 2, indexing="ij")
    outer_l, outer_w = np.meshgrid(LENGTH_EDGES[1:] / 2 + HALF_GAP_STEP, WIDTH_EDGES[1:] / 2, indexing="ij")
    outer = contact_possible(path, speed, outer_l.ravel(), outer_w.ravel(), EPS)
    inner = contact_possible(path, speed, inner_l.ravel(), inner_w.ravel(), -EPS)
    if np.any(inner & ~outer):
        raise ValueError("An inner-envelope collision escaped its outer envelope")
    return np.where(inner, HIT, np.where(outer, UNKNOWN, SAFE)).ravel().astype(np.int8)


def geometry_states(paths, speeds):
    return np.asarray([[grid_class(path, v) for path in paths] for v in speeds])


def initial_mask(states, probes):
    return ~np.any(states[:, :len(PROBES)] == -probes[:, :, None], axis=(0, 1))


def certify(states, alive):
    pred = np.zeros(states.shape[:-1], dtype=np.int8)
    if alive.any():
        domains = states[..., alive]
        pred[np.all(domains == SAFE, axis=-1)] = SAFE
        pred[np.all(domains == HIT, axis=-1)] = HIT
    return pred


def representatives(paths):
    keys = {}
    reps = []
    for i, path in enumerate(paths):
        normalized = np.where(path == 0, 0, path)
        reps.append(keys.setdefault(normalized.tobytes(), i))
    return np.asarray(reps)


def blind(data):
    predictions, reused, reps, alive_counts = [], [], [], []
    for i, (paths, speeds, probes) in enumerate(zip(data["paths"], data["speeds"], data["probes"], strict=True)):
        states = geometry_states(paths, speeds)
        alive = initial_mask(states, probes)
        pred = certify(states, alive)
        ids = representatives(paths)
        with_probe = pred.copy()
        targets = ids < len(PROBES)
        with_probe[:, targets] = probes[:, ids[targets]]
        predictions.append(pred)
        reused.append(with_probe)
        reps.append(ids)
        alive_counts.append(int(alive.sum()))
        if (i + 1) % 25 == 0:
            print(f"Blind certificates {i+1}/{len(data['id'])}", flush=True)
    return {"prediction": np.asarray(predictions), "prediction_with_exact_probe_reuse": np.asarray(reused),
            "representative": np.asarray(reps), "compatible_grid_cells": np.asarray(alive_counts)}


def freeze():
    lock = OUT / "blind-lock.json"
    if lock.is_file():
        raise ValueError("Blind certificate already frozen")
    start = monotonic()
    data = collect_inputs()
    features = OUT / "blind-features.npz"
    save_arrays(features, **data)
    predictions = OUT / "blind-predictions.npz"
    save_arrays(predictions, id=data["id"], actions=np.asarray(ACTIONS), **blind(data))
    inputs = [MANIFEST, PLAN, WORLD / "common-menu.json", WORLD / "native-il-menu/features.npz", Path(__file__)]
    save_json(lock, {"status": "locked_without_target_labels", "cases": len(data["id"]), "worlds": list(WORLDS),
                     "target_actions": list(ACTIONS[len(PROBES):]), "source_sha256": {p.name: digest(p) for p in inputs},
                     "features_sha256": digest(features), "certificates_sha256": digest(predictions), "cells": GAP_CELLS,
                     "seconds": monotonic() - start})
    print(f"Frozen independent certificates and {len(ACTIONS)-len(PROBES)} target actions", flush=True)


def recompute_truth(data):
    """After the freeze, recompute original sampled contacts using the withheld true geometry."""
    from world_motion_design import moving_boxes
    from world_pair_physics import library, signed_margin

    case_index = {r["id"]: r for r in read(MANIFEST)["cases"]}
    _, pairs = library()
    expected_il_file = WORLD / "native-il-menu/labels.npz"
    with np.load(expected_il_file, allow_pickle=False) as f:
        if f["world"].tolist() != list(WORLDS):
            raise ValueError("Archived IL world order changed")
        il = dict(zip(f["id"].tolist(), f["foreground_contact"], strict=True))
    with np.load(TASK / "results/motion-action-range/cells.npz", allow_pickle=False) as f:
        if f["actions"].tolist() != [*PROBES, *DENSE]:
            raise ValueError("Archived dense action order changed")
        dense = dict(zip(f["id"].tolist(), f["contact"], strict=True))
    results, geometry, parity = [], [], []
    for i, ident in enumerate(data["id"].tolist()):
        case = case_index[ident]
        dims = np.asarray(pairs[case["pair_id"]]["added_actor"]["wlh_m"], dtype=float)
        anchor = case["actor_anchor"]
        x, y, yaw = data["ego"][i, :3]
        c, s = np.cos(yaw), np.sin(yaw)
        center = (np.asarray(anchor["xy_m"]) - [x, y]) @ np.array([[c, -s], [s, c]])
        raw_yaw = anchor["yaw_rad"] - yaw
        angle = np.arctan2(np.sin(raw_yaw), np.cos(raw_yaw))
        result = np.zeros((2, len(ACTIONS)), dtype=bool)
        for w, speed in enumerate(data["speeds"][i]):
            actors = moving_boxes(center, angle, dims, speed, TIMES)
            for a, path in enumerate(data["paths"][i]):
                result[w, a] = any(signed_margin(p, b) <= 0 for p, b in zip(path, actors, strict=True))
        prior_rl = np.asarray(read(WORLD / "qwen-menu-cases" / (ident + ".json"))["h4"]["contact"], dtype=bool)
        archived = np.concatenate([dense[ident][:, :2], il[ident], prior_rl, dense[ident][:, 2:]], axis=1)
        parity.append(result == archived)
        results.append(np.where(archived, HIT, SAFE))
        valid_shape = bool(GAP_EDGES[0] <= center[0] <= GAP_EDGES[-1]
                           and LENGTH_EDGES[0] <= dims[1] <= LENGTH_EDGES[-1]
                           and WIDTH_EDGES[0] <= dims[0] <= WIDTH_EDGES[-1])
        valid_lane = bool(abs(center[1]) <= EPS and abs(angle) <= EPS)
        geometry.append({"id": ident, "gap_m": float(center[0]), "length_m": float(dims[1]),
                         "width_m": float(dims[0]), "lateral_deviation_m": float(center[1]),
                         "yaw_deviation_rad": float(angle), "in_grid_bounds": valid_shape,
                         "source_lane_matches_assumption": valid_lane})
        if (i + 1) % 25 == 0:
            print(f"Original geometry recheck {i+1}/{len(data['id'])}", flush=True)
    return np.asarray(results), np.asarray(parity), geometry


def run_query_policy(states, probes, reps, truth, targets, key, policy):
    """Emulate oracle requests separately in each (world, exact-trajectory) cell."""
    start_alive = initial_mask(states, probes)
    known = {(w, a): int(probes[w, a]) for a in range(len(PROBES)) for w in range(2)}
    representatives_in_pool = sorted({int(reps[a]) for a in targets if reps[a] >= len(PROBES)})
    pool = [(w, a) for a in representatives_in_pool for w in range(2)]
    rng = np.random.default_rng(int.from_bytes(sha256(key.encode()).digest()[:8], "big"))
    order = {pool[i]: n for n, i in enumerate(rng.permutation(len(pool)))}
    alive = start_alive.copy()
    receipts, budget_result = [], {}
    n_queries = 0
    for step in range(max(BUDGETS) + 1):
        pred = certify(states, alive)
        missing = [p for p in pool if p not in known and pred[p] == UNKNOWN]
        if step in BUDGETS:
            estimated = np.zeros_like(truth)
            for a in targets:
                real = int(reps[a])
                for w in range(2):
                    if (w, real) in known:
                        estimated[w, a] = known[w, real]
                    elif pred[w, real] != UNKNOWN:
                        estimated[w, a] = pred[w, real]
                    else:
                        estimated[w, a] = truth[w, real]
            check = estimated[:, targets] == truth[:, targets]
            budget_result[str(step)] = {"priority_calls": n_queries, "fallback_calls": len(missing),
                                        "target_calls": n_queries + len(missing), "including_probe_calls": n_queries + len(missing) + 4,
                                        "matches_exhaustive": bool(check.all()), "wrong_labels": int(np.count_nonzero(~check)),
                                        "dangerous_false_safe": int(np.count_nonzero((estimated[:, targets] == SAFE) & (truth[:, targets] == HIT))),
                                        "compatible_cells_after_priority": int(alive.sum())}
        if not missing or step == max(BUDGETS):
            continue
        if policy == "fixed_order":
            query = missing[0]
        elif policy == "random_order":
            query = min(missing, key=order.__getitem__)
        else:
            def split(p):
                options = states[p][alive]
                counts = (np.count_nonzero(options == SAFE), np.count_nonzero(options == HIT))
                return min(counts), sum(counts)
            query = max(missing, key=split)
        label = int(truth[query])
        known[query] = label
        alive &= states[query] != -label
        n_queries += 1
        w, a = query
        receipts.append({"world": WORLDS[w], "action": ACTIONS[a], "contact": label == HIT,
                         "compatible_cells": int(alive.sum())})
    return {"budgets": budget_result, "priority_query_trace": receipts, "deduplicated_target_exhaustive_calls": len(pool)}


def selective_counts(pred, truth, case_mask, indexes):
    used = pred[case_mask][:, :, indexes]
    actual = truth[case_mask][:, :, indexes]
    cert = used != UNKNOWN
    return {"targets": int(used.size), "certified": int(cert.sum()), "coverage": float(cert.mean()),
            "certified_safe": int((used == SAFE).sum()), "certified_contact": int((used == HIT).sum()),
            "abstain": int((~cert).sum()), "dangerous_false_safe": int(((used == SAFE) & (actual == HIT)).sum()),
            "false_contact": int(((used == HIT) & (actual == SAFE)).sum()),
            "actual_contacts": int((actual == HIT).sum())}


def summarize(data, blind_rows, truth, parity, truth_geometry, queries):
    all_targets = np.arange(len(PROBES), len(ACTIONS))
    families = {"all_targets": all_targets, "native_vla": all_targets[:len(IL) + len(RL)],
                "native_il": all_targets[:len(IL)], "native_rl": all_targets[len(IL):len(IL) + len(RL)],
                "dense_controls": all_targets[len(IL) + len(RL):]}
    partitions = {"all195": np.ones(len(truth), dtype=bool), "development": data["fold"] < 3,
                  "calibration": data["fold"] == 3, "heldout4": data["fold"] == 4,
                  **{f"fold{i}": data["fold"] == i for i in range(5)}}
    per_group = {g: selective_counts(blind_rows["prediction"], truth, data["group"] == g, all_targets)
                 for g in sorted(set(data["group"]))}
    hit_errors = []
    for i, w, a in np.argwhere((blind_rows["prediction"] == SAFE) & (truth == HIT)):
        hit_errors.append({"id": str(data["id"][i]), "world": WORLDS[w], "action": ACTIONS[a],
                           "true_geometry": truth_geometry[i]})
    populations = {}
    rep = blind_rows["representative"]
    for pop, mask in partitions.items():
        if not mask.any():
            continue
        rec = {"cases": int(mask.sum()), "reconstructions": len(set(data["group"][mask])), "families": {}}
        for tag, indexes in families.items():
            pure = selective_counts(blind_rows["prediction"], truth, mask, indexes)
            reused = selective_counts(blind_rows["prediction_with_exact_probe_reuse"], truth, mask, indexes)
            unique_paths = np.array([len({int(rep[i, a]) for a in indexes}) for i in range(len(rep))])
            dup_probe = np.count_nonzero(rep[mask][:, indexes] < len(PROBES))
            rec["families"][tag] = {"geometry_only": pure, "including_exact_probe_reuse": reused,
                                    "duplicate_world_action_labels_within_family": int(2 * (mask.sum() * len(indexes) - unique_paths[mask].sum())),
                                    "exact_probe_duplicate_world_action_labels": int(2 * dup_probe)}
        interval = ci_factory(data["group"][mask])
        costs = {}
        for scope, labels_per_case in (("native_vla", 2 * len(families["native_vla"])), ("all_targets", 2 * len(all_targets))):
            rows = [r[scope] for i, r in enumerate(queries) if mask[i]]
            baseline = np.asarray([r["maximum_split"]["deduplicated_target_exhaustive_calls"] for r in rows])
            rec_cost = {"nominal_exhaustive_target_calls_per_case": labels_per_case,
                        "nominal_exhaustive_with_probes_per_case": labels_per_case + 4,
                        "deduplicated_exhaustive_target_calls": interval(baseline),
                        "deduplicated_exhaustive_total_target_calls": int(baseline.sum()), "by_budget": {}}
            for b in map(str, BUDGETS):
                values = {p: np.asarray([r[p]["budgets"][b]["target_calls"] for r in rows]) for p in QUERY_POLICIES}
                rec_cost["by_budget"][b] = {p: {
                    "target_calls_per_case": interval(v), "total_target_calls": int(v.sum()),
                    "including_four_probe_calls_per_case": interval(v + 4), "total_calls_including_probes": int(v.sum() + 4 * len(v)),
                    "saved_vs_exact_deduplicated_exhaustive": interval(baseline - v),
                    "matches_exhaustive_cases": sum(r[p]["budgets"][b]["matches_exhaustive"] for r in rows),
                    "wrong_labels": sum(r[p]["budgets"][b]["wrong_labels"] for r in rows),
                    "dangerous_false_safe": sum(r[p]["budgets"][b]["dangerous_false_safe"] for r in rows),
                } for p, v in values.items()}
                rec_cost["by_budget"][b]["maximum_split_minus_fixed"] = interval(values["maximum_split"] - values["fixed_order"])
                rec_cost["by_budget"][b]["maximum_split_minus_random"] = interval(values["maximum_split"] - values["random_order"])
            costs[scope] = rec_cost
        rec["real_scoring_costs"] = costs
        populations[pop] = rec
    return {"cases": len(truth), "worlds": list(WORLDS), "target_actions": list(ACTIONS[len(PROBES):]),
            "compatible_grid_empty_cases": int((blind_rows["compatible_grid_cells"] == 0).sum()),
            "true_geometry_outside_grid_cases": [g["id"] for g in truth_geometry if not g["in_grid_bounds"]],
            "true_geometry_outside_lane_cases": [g["id"] for g in truth_geometry if not g["source_lane_matches_assumption"]],
            "independent_sat_vs_archival_mismatches": int(np.count_nonzero(~parity)),
            "dangerous_false_safe_detail": hit_errors, "populations": populations, "by_reconstruction": per_group}


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def verify():
    lock_file = OUT / "blind-lock.json"
    feature_file = OUT / "blind-features.npz"
    prediction_file = OUT / "blind-predictions.npz"
    lock = read(lock_file)
    original_code = OUT / "blind-source.py"
    if not original_code.is_file():
        original_code = Path(__file__)
    if (lock["status"] != "locked_without_target_labels" or lock["features_sha256"] != digest(feature_file)
            or lock["certificates_sha256"] != digest(prediction_file)
            or lock["source_sha256"][Path(__file__).name] != digest(original_code)):
        raise ValueError("Blind geometry certification changed before validation")
    data, blind_rows = load(feature_file), load(prediction_file)
    if not np.array_equal(data["id"], blind_rows["id"]) or blind_rows["actions"].tolist() != list(ACTIONS):
        raise ValueError("Frozen input and prediction roster differ")
    start = monotonic()
    truth, parity, geometry = recompute_truth(data)
    if not np.array_equal(truth[:, :, :len(PROBES)], data["probes"]):
        raise ValueError("Archived source probe contact labels differ from the blind inputs")
    queries = []
    for i, ident in enumerate(data["id"].tolist()):
        states = geometry_states(data["paths"][i], data["speeds"][i])
        probes, reps = data["probes"][i], blind_rows["representative"][i]
        alive = initial_mask(states, probes)
        if alive.sum() != blind_rows["compatible_grid_cells"][i] or not np.array_equal(certify(states, alive), blind_rows["prediction"][i]):
            raise ValueError(f"Frozen certificates did not reproduce for {ident}")
        result = {"id": ident, "group": str(data["group"][i]), "fold": int(data["fold"][i])}
        for name, lim in (("native_vla", VLA_END), ("all_targets", len(ACTIONS))):
            targets = np.arange(len(PROBES), lim)
            result[name] = {p: run_query_policy(states, probes, reps, truth[i], targets, ident + ":" + name, p)
                            for p in QUERY_POLICIES}
        queries.append(result)
        if (i + 1) % 25 == 0:
            print(f"Verified and replayed label requests {i+1}/{len(data['id'])}", flush=True)
    actual_file = OUT / "verified-contacts.npz"
    query_file = OUT / "query-traces.json"
    save_arrays(actual_file, id=data["id"], actions=np.asarray(ACTIONS), actual=truth, sat_matches_archive=parity)
    save_json(OUT / "true-geometry-audit.json", {"rows": geometry})
    save_json(query_file, {"rows": queries})
    result = summarize(data, blind_rows, truth, parity, geometry, queries)
    result.update(blind_lock_sha256=digest(lock_file), oracle_contacts_sha256=digest(actual_file),
                  queries_sha256=digest(query_file), verify_code_sha256=digest(Path(__file__)),
                  seconds=monotonic() - start)
    save_json(OUT / "summary.json", result)
    print(f"Verified {len(data['id'])} cases, geometry and budget replay complete", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("freeze", "verify"))
    args = p.parse_args()
    if args.stage == "freeze":
        freeze()
    else:
        verify()


if __name__ == "__main__":
    main()
