"""Run the locked wide-support sensitivity and the independently timed blind panel."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

import motion_label_transport as base
from feedback_data import TASK, save_arrays, save_json
from qwen_cohort import digest, read

ROOT = base.OUT
NEW = TASK / "results/world-gap-shift"
PLAN = ROOT / "wide-protocol-frozen.md"
WIDE_GRID = {"gap_m": [0.0, 100.0, 0.5], "length_m": [1.0, 15.0, 1.0], "width_m": [0.5, 4.5, 0.5]}
SCOPES = ("native_vla", "all_targets")
FAMILIES = ["fixed_probe"] * 2 + ["native_il"] * 3 + ["native_rl"] * 2 + ["dense_control"] * 21
LABELS = {"safe": -1, "abstain": 0, "contact": 1}


def use_wide_grid():
    def edges(spec):
        begin, end, step = spec
        return np.arange(begin, end + step / 2, step)

    base.GAP_EDGES = edges(WIDE_GRID["gap_m"])
    base.LENGTH_EDGES = edges(WIDE_GRID["length_m"])
    base.WIDTH_EDGES = edges(WIDE_GRID["width_m"])
    base.GAPS = (base.GAP_EDGES[:-1] + base.GAP_EDGES[1:]) / 2
    base.SIZE_SHAPE = len(base.LENGTH_EDGES) - 1, len(base.WIDTH_EDGES) - 1
    base.GAP_SHAPE = (*base.SIZE_SHAPE, len(base.GAPS))
    base.GAP_CELLS = int(np.prod(base.GAP_SHAPE))
    base.HALF_GAP_STEP = (base.GAP_EDGES[1] - base.GAP_EDGES[0]) / 2


def input_names(menus):
    if menus["fixed2"] != list(base.PROBES) or menus["dense23"] != [*base.PROBES, *base.DENSE]:
        raise ValueError("New blind controls are out of order")
    if menus["il3"] != ["native_il", "retimed_alpha_065", "retimed_alpha_025"] or menus["rl2"] != ["native_rl", "retimed_alpha_040"]:
        raise ValueError("New blind native candidates are out of order")
    return [*base.PROBES, *menus["il3"], *menus["rl2"], *base.DENSE]


def blind54_inputs():
    features, probes = NEW / "blind-features.json", NEW / "probe-only.json"
    f, p = read(features), read(probes)
    names = input_names(f["menu_order"])
    if p.get("world_order", ["slow", "fast"]) != list(base.WORLDS) or p.get("action_order", list(base.PROBES)) != list(base.PROBES):
        raise ValueError("New probes must use slow/fast and proceed/yield45")
    if p.get("features_sha256", digest(features)) != digest(features):
        raise ValueError("The initial probe file is bound to different blind candidate tracks")
    groups = {}
    for row in f["rows"]:
        target = groups.setdefault(row["id"], {})
        if row["name"] in target:
            raise ValueError("A blind candidate appears twice")
        target[row["name"]] = row["local_xy_yaw_17"]
    if len(p["rows"]) != 54 or len(groups) != 54 or set(groups) != {r["id"] for r in p["rows"]}:
        raise ValueError("Expected exactly 54 feature and initial-probe IDs")
    rows = []
    keys = ("id", "group", "fold", "dataset", "paths", "speeds", "probes")
    for probe in p["rows"]:
        values = np.asarray(probe["contact"])
        if values.shape != (2, 2) or not np.isin(values, [0, 1]).all():
            raise ValueError("Each new blind case requires four true original-episode probes")
        identified = probe["id"]
        paths = np.asarray([groups[identified][k] for k in names], dtype=float)
        if paths.shape != (len(names), 17, 3) or not np.isfinite(paths).all() or np.any(paths[:, 0] != 0):
            raise ValueError("New input action paths are missing their specified origins")
        speed = np.asarray([probe["speed_m_s"][k] for k in base.WORLDS], dtype=float)
        if not np.isfinite(speed).all() or speed[0] >= speed[1]:
            raise ValueError("Invalid prespecified synthetic world speeds")
        rows.append((identified, probe["group"], probe["fold"], probe["dataset"], paths, speed, np.where(values, base.HIT, base.SAFE)))
    return {k: np.asarray(v) for k, v in zip(keys, zip(*rows, strict=True), strict=True)}, [features, probes]


def fingerprint(path):
    return sha256(np.ascontiguousarray(path, dtype="<f8").tobytes()).hexdigest()


def path_fingerprints(data, pred, folder, lock):
    save_json(folder / "blind-path-fingerprints.json", {"blind_lock_sha256": digest(lock), "worlds": list(base.WORLDS),
              "state_codes": LABELS, "actions": list(base.ACTIONS), "families": FAMILIES, "trajectory_shape": [17, 3],
              "representation": "C-contiguous little-endian float64 local XY+yaw bytes",
              "rows": [{"id": case, "trajectory_sha256": [fingerprint(p) for p in tracks],
                        "first_exact_representative_index": pred["representative"][i].tolist()}
                       for i, (case, tracks) in enumerate(zip(data["id"].tolist(), data["paths"], strict=True))]})


def freeze(folder, panel):
    lock = folder / "blind-lock.json"
    if lock.is_file():
        existing = read(lock)
        if existing["panel"] != panel or existing["protocol_sha256"] != digest(PLAN):
            raise ValueError("Existing blind freeze uses a different panel")
        if not (folder / "blind-path-fingerprints.json").is_file():
            features, poses = folder / "blind-features.npz", folder / "blind-predictions.npz"
            if digest(features) != existing["features_sha256"] or digest(poses) != existing["predictions_sha256"]:
                raise ValueError("Incomplete blind freeze has different features or certificates")
            path_fingerprints(base.load(features), base.load(poses), folder, lock)
        return
    if panel == "wide195":
        source = ROOT / "blind-features.npz"
        original = read(ROOT / "blind-lock.json")
        if original["features_sha256"] != digest(source):
            raise ValueError("The original blind feature export changed")
        data, inputs = base.load(source), [source]
    else:
        data, inputs = blind54_inputs()
    start = perf_counter()
    result = base.blind(data)
    seconds = perf_counter() - start
    features = folder / "blind-features.npz"
    preds = folder / "blind-predictions.npz"
    save_arrays(features, **data)
    save_arrays(preds, id=data["id"], actions=np.asarray(base.ACTIONS), **result)
    save_json(lock, {"status": "locked_without_target_labels", "panel": panel, "cases": len(data["id"]),
                     "bounds_step_m": WIDE_GRID, "cells": base.GAP_CELLS, "source_inputs_sha256": {str(p): digest(p) for p in inputs},
                     "features_sha256": digest(features), "predictions_sha256": digest(preds), "protocol_sha256": digest(PLAN),
                     "code_sha256": {Path(__file__).name: digest(Path(__file__)), Path(base.__file__).name: digest(Path(base.__file__))},
                     "certificate_stage_wall_s": seconds})
    path_fingerprints(data, result, folder, lock)
    print(f"{panel}: {len(data['id'])} frozen, {seconds:.3f} CPU seconds", flush=True)


def time_native32():
    acceptance = TASK / "results/world-motion-env/acceptance-4s.json"
    handoff = read(acceptance)
    per_arm, per_step, setup = [], [], []
    for part in handoff["arm_receipts"].values():
        receipt = Path(part["path"])
        if part["sha256"] != digest(receipt):
            raise ValueError("Archived native HUGSIM timing receipt changed")
        d = read(receipt)
        setup.append(d["initialized_seconds"])
        for arms in d["arms"].values():
            for arm in arms.values():
                times = [step["step_seconds"] for step in arm["steps"]]
                per_arm.append(sum(times))
                per_step.extend(times)
    if len(per_arm) != 32 or len(per_step) != handoff["native_steps"]:
        raise ValueError("Native HUGSIM timing incomplete")
    return {"source_receipt": str(acceptance), "source_receipt_sha256": digest(acceptance), "arms": len(per_arm),
            "real_env_steps": len(per_step), "environment_step_wall_s_sum": sum(per_step),
            "environment_step_wall_s_mean": float(np.mean(per_step)), "environment_step_wall_s_median": float(np.median(per_step)),
            "per_arm_environment_step_wall_s_mean": float(np.mean(per_arm)),
            "per_arm_environment_step_wall_s_median": float(np.median(per_arm)),
            "scene_initialization_wall_s_sum": sum(setup), "scene_initialization_wall_s_mean": float(np.mean(setup)),
            "counted_cost": "env.step intervals and separately measured per scene initialization; not full program wall clock"}


def true_new54(data):
    """Call only after the wide predictions have been frozen against probe-only inputs."""
    from world_gap_shift_scores import ego_state
    from world_pair_physics import library

    raw = read(NEW / "private-labels.json")
    feature_names = input_names(read(NEW / "blind-features.json")["menu_order"])
    if raw["world_order"] != list(base.WORLDS) or raw["features_sha256"] != digest(NEW / "blind-features.json"):
        raise ValueError("Private truth need the same targets as the blind exports")
    order = [raw["action_order"].index(name) for name in feature_names]
    manifest = TASK / "inputs/world-gap-shift/manifest.json"
    if raw["manifest_sha256"] != digest(manifest):
        raise ValueError("Private labels disagreed with the frozen collection")
    roster = {r["id"]: r for r in read(manifest)["cases"]}
    private = {r["id"]: r for r in raw["rows"]}
    _, pairs = library()
    geom, truth = [], []
    for i, ident in enumerate(data["id"].tolist()):
        p, case = private[ident], roster[ident]
        if (p["group"] != data["group"][i] or p["fold"] != data["fold"][i]
                or not np.array_equal(p["actor_speed_m_s"], data["speeds"][i])):
            raise ValueError("New blind probe metadata differs from the checked target labels")
        w, length, _ = pairs[case["pair_id"]]["added_actor"]["wlh_m"]
        gap = p["actor_headway_m"]
        ego = ego_state(case)
        cx, sx = np.cos(ego[2]), np.sin(ego[2])
        anchor = case["actor_anchor"]
        local = (np.asarray(anchor["xy_m"]) - ego[:2]) @ np.array([[cx, -sx], [sx, cx]])
        diff = anchor["yaw_rad"] - ego[2]
        yaw = float(np.arctan2(np.sin(diff), np.cos(diff)))
        if not np.isclose(local[0], gap, atol=base.EPS, rtol=0):
            raise ValueError("Private headway differs from the controller pose coordinate")
        domain = bool(0 <= gap <= 100 and 1 <= length <= 15 and .5 <= w <= 4.5)
        g = {"id": ident, "gap_m": gap, "length_m": length, "width_m": w, "in_grid_bounds": domain,
             "source_lane_matches_assumption": bool(abs(local[1]) <= base.EPS and abs(yaw) <= base.EPS),
             "lateral_deviation_m": float(local[1]), "yaw_deviation_rad": yaw,
             "decision_step": int(case["decision_step"])}
        geom.append(g)
        truth.append(np.where(np.asarray(p["foreground_contact"])[:, order], base.HIT, base.SAFE))
    return np.asarray(truth), geom


def time_true_geometry(data, geometry, truth):
    from world_motion_design import moving_boxes
    from world_pair_physics import signed_margin

    checks = []
    elapsed = 0.0
    for features, speeds, g, expected in zip(data["paths"], data["speeds"], geometry, truth, strict=True):
        size = [g["width_m"], g["length_m"], 1.5]
        center = np.asarray([g["gap_m"], g.get("lateral_deviation_m", 0)])
        started = perf_counter()
        actors = [moving_boxes(center, g.get("yaw_deviation_rad", 0.0), size, v, base.TIMES) for v in speeds]
        actual = [[any(signed_margin(e, a) <= 0 for e, a in zip(path, other, strict=True))
                   for path in features] for other in actors]
        elapsed += perf_counter() - started
        checks.append(np.where(actual, base.HIT, base.SAFE) == expected)
    return np.asarray(checks), {"cases": len(truth), "world_action_calls": int(truth.size), "wall_s": elapsed,
                                "wall_s_per_case": elapsed / len(truth), "wall_s_per_world_action": elapsed / truth.size,
                                "counted_cost": "construct actors and run native signed_margin up to all 17 ticks for each action"}


def budget_visibility(data, states, reps, traces, budget, scope):
    paid = np.zeros((2, len(base.ACTIONS)), dtype=np.int8)
    paid[:, :2] = data["probes"]
    alive = base.initial_mask(states, data["probes"])
    target_end = base.VLA_END if scope == "native_vla" else len(base.ACTIONS)
    access = [(w, a) for a in range(2) for w in range(2)]
    for q in traces[:budget]:
        w = base.WORLDS.index(q["world"])
        a = base.ACTIONS.index(q["action"])
        label = base.HIT if q["contact"] else base.SAFE
        if not 2 <= a < target_end or paid[w, a] != 0:
            raise ValueError("Student-visible oracle request outside its menu or budget")
        paid[w, a] = label
        alive &= states[w, a] != -label
        access.append((w, a))
    certificate = base.certify(states, alive)
    certificate[:, target_end:] = 0
    certificate[:, :2] = 0
    certificate = np.where(paid != 0, 0, certificate)
    visible = np.where(paid != 0, paid, certificate)
    for a in range(2, target_end):
        visible[:, a] = np.where(paid[:, reps[a]] == 0, visible[:, a], paid[:, reps[a]])
    if np.count_nonzero(paid) != len(access):
        raise ValueError("Visible student labels include unqueried feedback")
    return paid, certificate, visible, access


def matrices(data, pred, folder, truth=None, independent_queries=None):
    """Produce correct query traces and isolated student files for each separate budget."""
    n = len(data["id"])
    shape = (n, len(SCOPES), len(base.QUERY_POLICIES), 2, len(base.ACTIONS))
    by_budget = {b: {k: np.zeros(shape, dtype=np.int8) for k in ("paid", "certificate", "visible")}
                 for b in base.BUDGETS}
    access_rows = {b: [] for b in base.BUDGETS}
    traces_all = []
    grid_wall, lookup_wall, queries_wall, visibility_wall = [], [], [], []
    for i, ident in enumerate(data["id"].tolist()):
        started = perf_counter()
        states = base.geometry_states(data["paths"][i], data["speeds"][i])
        grid_wall.append(perf_counter() - started)
        probes, reps = data["probes"][i], pred["representative"][i]
        started = perf_counter()
        alive = base.initial_mask(states, probes)
        selected = base.certify(states, alive)
        lookup_wall.append(perf_counter() - started)
        if not np.array_equal(selected, pred["prediction"][i]) or alive.sum() != pred["compatible_grid_cells"][i]:
            raise ValueError("Blind certification changed at scoring handoff")
        track_hashes = [fingerprint(t) for t in data["paths"][i]]
        trace = {"id": ident, "group": str(data["group"][i]), "fold": int(data["fold"][i])}
        trace_time, visible_time = 0.0, 0.0
        for s, scope in enumerate(SCOPES):
            last = base.VLA_END if scope == "native_vla" else len(base.ACTIONS)
            targets = np.arange(2, last)
            trace[scope] = {}
            for j, policy in enumerate(base.QUERY_POLICIES):
                started = perf_counter()
                q = (base.run_query_policy(states, probes, reps, truth[i], targets, ident + ":" + scope, policy)
                     if truth is not None else independent_queries[ident][scope][policy])
                trace_time += perf_counter() - started
                trace[scope][policy] = q
                started = perf_counter()
                for b in base.BUDGETS:
                    p, cert, vis, access = budget_visibility({"probes": probes}, states, reps, q["priority_query_trace"], b, scope)
                    payload = by_budget[b]
                    for k, v in (("paid", p), ("certificate", cert), ("visible", vis)):
                        payload[k][i, s, j] = v
                    access_rows[b].append({"id": ident, "scope": scope, "policy": policy,
                          "access_ids": [f"{ident}|{base.WORLDS[w]}|{track_hashes[a]}" for w, a in access],
                          "world_action_indexes": [[w, a] for w, a in access]})
                visible_time += perf_counter() - started
        traces_all.append(trace)
        queries_wall.append(trace_time)
        visibility_wall.append(visible_time)
    prefix = folder / "visible-training"
    bind = {"blind_features_sha256": digest(folder / "blind-features.npz"),
            "blind_predictions_sha256": digest(folder / "blind-predictions.npz")}
    if independent_queries is None:
        save_json(folder / "query-traces.json", {"rows": traces_all})
    files = {}
    for b, data_at_b in by_budget.items():
        path = prefix / f"budget-{b}.npz"
        visits = prefix / f"budget-{b}-access.json"
        save_arrays(path, id=data["id"], fold=data["fold"], group=data["group"], scopes=np.asarray(SCOPES),
                    policies=np.asarray(base.QUERY_POLICIES), worlds=np.asarray(base.WORLDS),
                    actions=np.asarray(base.ACTIONS), priority_budget=np.asarray(b), **data_at_b)
        save_json(visits, {"priority_budget": b, "state_codes": LABELS, "rows": access_rows[b]})
        files[str(b)] = {"labels_sha256": digest(path), "access_sha256": digest(visits)}
    save_json(prefix / "acceptance.json", {"status": "accepted", "fallback_labels_used": False, "budgets": files,
                                           "arrays": {"paid": "exact queried labels only", "certificate": "geometry certificates excluding directly paid labels",
                                                      "visible": "paid, inferred and exact duplicate labels"}, **bind})
    query_timing = "queries_all_three_orders_two_menus" if truth is not None else "lookup_of_previous_query_replays"
    timing = {k: {"sum_wall_s": sum(values), "median_case_wall_s": float(np.median(values))} for k, values in (
        ("sat_grid_build", grid_wall), ("initial_certificate_lookup", lookup_wall), (query_timing, queries_wall),
        ("student_visibility_materialize", visibility_wall))}
    return traces_all, timing


def partition_metrics(data, prediction, truth, geometry, queries, overall):
    pred = prediction["prediction"]
    all_mask = np.ones(len(truth), dtype=bool)
    partitions = {"all": all_mask, **{f"fold_{n}": data["fold"] == n for n in sorted(set(data["fold"]))}}
    if "dataset" in data:
        partitions.update({f"source_{name}": data["dataset"] == name for name in sorted(set(data["dataset"]))})
    if "phase" in data:
        partitions.update({f"phase_{name}": data["phase"] == name for name in sorted(set(data["phase"]))})
    if "decision_step" in geometry[0]:
        gap = np.asarray([r["gap_m"] for r in geometry])
        partitions.update({"headway_10_18": gap < 18, "headway_18_26": (18 <= gap) & (gap < 26), "headway_26_34": gap >= 26})
        step = np.asarray([r["decision_step"] for r in geometry])
        partitions.update({"step_06_10": step <= 10, "step_11_15": (11 <= step) & (step <= 15), "step_16_20": step >= 16})
        slow, fast = data["speeds"].T
        partitions.update({"speed_slow_below_1p4": slow < 1.4, "speed_slow_atleast_1p4": slow >= 1.4,
                           "speed_fast_below_5p5": fast < 5.5, "speed_fast_atleast_5p5": fast >= 5.5})
    supplied = overall["populations"]
    for tag, mask in partitions.items():
        idx = np.flatnonzero(mask)
        if not len(idx):
            continue
        ci = base.ci_factory(data["group"][idx])
        entry = {"cases": len(idx), "reconstructions": len(set(data["group"][idx])), "actions": {}, "cost_at_priority_4": {}}
        for a, name in enumerate(base.ACTIONS[2:], 2):
            entry["actions"][name] = {"both_worlds": base.selective_counts(pred, truth, mask, [a]),
                                      **{world: base.selective_counts(pred[:, w:w + 1], truth[:, w:w + 1], mask, [a])
                                         for w, world in enumerate(base.WORLDS)}}
        for scope in SCOPES:
            values = {policy: np.asarray([queries[i][scope][policy]["budgets"]["4"]["including_probe_calls"] for i in idx])
                      for policy in base.QUERY_POLICIES}
            entry["cost_at_priority_4"][scope] = {**{p: ci(a) for p, a in values.items()},
                   "maximum_split_minus_fixed": ci(values["maximum_split"] - values["fixed_order"]),
                   "maximum_split_minus_random": ci(values["maximum_split"] - values["random_order"])}
        supplied[tag] = supplied.get(tag, {}) | entry
    return overall


def finish(folder, panel):
    lock = read(folder / "blind-lock.json")
    if (lock["status"] != "locked_without_target_labels" or lock["panel"] != panel or lock["bounds_step_m"] != WIDE_GRID
            or lock["features_sha256"] != digest(folder / "blind-features.npz")
            or lock["predictions_sha256"] != digest(folder / "blind-predictions.npz")
            or lock["protocol_sha256"] != digest(PLAN)
            or any(digest(Path(path)) != sha for path, sha in lock["source_inputs_sha256"].items())):
        raise ValueError("The wide-support freeze or isolated source inputs changed")
    data, pred = base.load(folder / "blind-features.npz"), base.load(folder / "blind-predictions.npz")
    if panel == "wide195":
        truth = base.load(ROOT / "verified-contacts.npz")["actual"]
        geometry = read(ROOT / "true-geometry-audit.json")["rows"]
        for row in geometry:
            row["in_grid_bounds"] = bool(0 <= row["gap_m"] <= 100 and 1 <= row["length_m"] <= 15 and .5 <= row["width_m"] <= 4.5)
    else:
        truth, geometry = true_new54(data)
    if not np.array_equal(truth[:, :, :2], data["probes"]):
        raise ValueError("Target truth fails the initial probe label parity")
    parity, geom_timer = time_true_geometry(data, geometry, truth)
    if not parity.all():
        raise ValueError("Original sampled SAT disagrees with the held target label export")
    queries, student_timer = matrices(data, pred, folder, truth=truth)
    summary = base.summarize(data, pred, truth, parity, geometry, queries)
    if panel == "blind54":
        summary["populations"]["all54"] = summary["populations"].pop("all195")
    summary = partition_metrics(data, pred, truth, geometry, queries, summary)
    truth_path = folder / "verified-contacts.npz"
    save_arrays(truth_path, id=data["id"], actual=truth, actions=pred["actions"], sat_matches_archive=parity)
    save_json(folder / "true-geometry-audit.json", {"rows": geometry})
    result_path = folder / "summary.json"
    time_path = folder / "wall-clock.json"
    save_json(time_path, {"privileged_direct_cpu_sat": geom_timer, "certificate_and_queries_cpu": student_timer,
                         "native_gpu_hugsim_32_arms": time_native32(), "number_of_calls_is_not_wall_clock": True})
    summary.update(panel=panel, bounds_step_m=WIDE_GRID, blind_lock_sha256=digest(folder / "blind-lock.json"),
                   verified_contacts_sha256=digest(truth_path), wall_clock_sha256=digest(time_path))
    save_json(result_path, summary)
    save_json(folder / "acceptance.json", {"status": "accepted", "cases": len(data["id"]), "supports": base.GAP_CELLS,
                  "summary_sha256": digest(result_path), "visible_training_sha256": digest(folder / "visible-training/acceptance.json"),
                  "oracle_sat_mismatch": summary["independent_sat_vs_archival_mismatches"]})
    print(f"{panel}: verified {len(data['id'])} cases and all budgets", flush=True)


def original_visible():
    lock = read(ROOT / "blind-lock.json")
    feat, pred = ROOT / "blind-features.npz", ROOT / "blind-predictions.npz"
    if lock["features_sha256"] != digest(feat) or lock["certificates_sha256"] != digest(pred):
        raise ValueError("Original narrow-support input freeze changed")
    traces = {r["id"]: r for r in read(ROOT / "query-traces.json")["rows"]}
    _, timing = matrices(base.load(feat), base.load(pred), ROOT, independent_queries=traces)
    save_json(ROOT / "certificate-timing.json", timing)
    print("original narrow support: separate student-visible budgets and access traces created", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=("wide195", "blind54", "original-visible"))
    p.add_argument("stage", choices=("freeze", "verify"))
    args = p.parse_args()
    if args.panel == "original-visible":
        if args.stage != "verify":
            raise ValueError("Reuse the original already frozen narrow-support predictions")
        original_visible()
        return
    use_wide_grid()
    folder = ROOT / args.panel
    if args.stage == "freeze":
        freeze(folder, args.panel)
    else:
        finish(folder, args.panel)


if __name__ == "__main__":
    main()
