"""Freeze and audit the crossing-lane version of the geometry label teacher."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

import motion_label_transport as base
import motion_label_transport_extended as ext
from feedback_data import TASK, save_arrays, save_json
from motion_clearance import geometry as following_threshold
from qwen_cohort import digest, read

INPUT = TASK / "results/world-crossing"
OUTPUT = base.OUT / "crossing"
PLAN = TASK / "notes/motion-label-transport-crossing.md"
CROSSING_MANIFEST = TASK / "inputs/world-crossing/manifest.json"


def lane_frame(paths, intersection, travel_yaw):
    """Put upstream at +x and rotate CCW headings along with XY."""
    angle = travel_yaw + np.pi
    c, s = np.cos(angle), np.sin(angle)
    xy = (paths[:, :, :2] - intersection) @ np.array([[c, -s], [s, c]])
    yaw = paths[:, :, 2] - angle
    return np.concatenate((xy, np.arctan2(np.sin(yaw), np.cos(yaw))[:, :, None]), axis=-1)


def crossing_inputs():
    feature_file, probe_file = INPUT / "blind-features.json", INPUT / "probe-only.json"
    features, probes = read(feature_file), read(probe_file)
    order = ext.input_names(features["menu_order"])
    if probes.get("features_sha256", digest(feature_file)) != digest(feature_file):
        raise ValueError("The crossing input probes bind to different local replays")
    if (probes.get("world_order", list(base.WORLDS)) != list(base.WORLDS)
            or probes.get("action_order", list(base.PROBES)) != list(base.PROBES)):
        raise ValueError("The crossing probe layout changed")
    groups = {}
    for x in features["rows"]:
        group = groups.setdefault(x["id"], {})
        if x["name"] in group:
            raise ValueError("Duplicated crossing trajectory name for one case")
        group[x["name"]] = x["local_xy_yaw_17"]
    rows = probes["rows"]
    if len(set(r["id"] for r in rows)) != len(rows) or set(groups) != {r["id"] for r in rows}:
        raise ValueError("Crossing candidate and probe IDs drifted")
    if len(rows) != 15 or len({r["group"] for r in rows}) != 5:
        raise ValueError("Expected all 15 cases from five intersections in the accepted crossing board")
    out = []
    for r in rows:
        ident = r["id"]
        labels = np.asarray(r["contact"])
        xy = np.asarray(r["intersection_local_xy_m"], dtype=float)
        phi = float(r["actor_travel_yaw_local_rad"])
        paths = np.asarray([groups[ident][name] for name in order], dtype=float)
        v = np.asarray([r["speed_m_s"][w] for w in base.WORLDS], dtype=float)
        if (labels.shape != (2, 2) or not np.isin(labels, [0, 1]).all() or xy.shape != (2,)
                or paths.shape != (len(order), 17, 3) or np.any(paths[:, 0] != 0) or not np.isfinite(paths).all()
                or not np.isfinite(phi) or not np.isfinite(xy).all() or not 0 < v[0] < v[1] or not np.isfinite(v).all()):
            raise ValueError(f"The crossing inputs for {ident} fail their public schema")
        transformed = lane_frame(paths, xy, phi)
        out.append((ident, r["group"], r["fold"], r["dataset"], transformed, -v,
                    np.where(labels, base.HIT, base.SAFE), xy, phi, paths))
    names = ("id", "group", "fold", "dataset", "paths", "speeds", "probes", "crossing_a", "travel_yaw", "ego_paths")
    return {k: np.asarray(v) for k, v in zip(names, zip(*out, strict=True), strict=True)}, (feature_file, probe_file)


def following_only(data):
    predicted, nums = [], []
    for local, v, probe in zip(data["ego_paths"], data["speeds"], data["probes"], strict=True):
        required, _ = following_threshold(local, -v)
        h = base.GAP_EDGES[1:] < required[:, :, None] - base.EPS
        s = base.GAP_EDGES[:-1] > required[:, :, None] + base.EPS
        states = np.tile(np.where(h, base.HIT, np.where(s, base.SAFE, base.UNKNOWN)), (1, 1, np.prod(base.SIZE_SHAPE)))
        mask = base.initial_mask(states, probe)
        predicted.append(base.certify(states, mask))
        nums.append(mask.sum())
    return np.asarray(predicted), np.asarray(nums)


def freeze():
    lock = OUTPUT / "blind-lock.json"
    if lock.is_file():
        prior = read(lock)
        if prior["protocol_sha256"] != digest(PLAN):
            raise ValueError("The crossing freeze protocol changed")
        return
    data, inputs = crossing_inputs()
    start = perf_counter()
    primary = base.blind(data)
    baseline, compat = following_only(data)
    seconds = perf_counter() - start
    features = OUTPUT / "blind-features.npz"
    pred = OUTPUT / "blind-predictions.npz"
    save_arrays(features, **data)
    save_arrays(pred, id=data["id"], actions=np.asarray(base.ACTIONS), **primary,
                longitudinal_threshold=baseline, longitudinal_compatible_cells=compat)
    save_json(lock, {"status": "locked_without_target_labels", "panel": "crossing", "cases": len(data["id"]),
              "sources": {str(p): digest(p) for p in inputs}, "wide_support_sha256": digest(ext.PLAN),
              "features_sha256": digest(features), "predictions_sha256": digest(pred), "protocol_sha256": digest(PLAN),
              "bounds_step_m": ext.WIDE_GRID, "code_sha256": {Path(p).name: digest(Path(p)) for p in (
                  __file__, base.__file__, ext.__file__)}, "certificate_stage_wall_s": seconds})
    ext.path_fingerprints(data, primary, OUTPUT, lock)
    save_json(OUTPUT / "blind-ego-frame-fingerprints.json", {"actions": list(base.ACTIONS),
              "rows": [{"id": i, "ego_frame_trajectory_sha256": [ext.fingerprint(p) for p in paths]}
                       for i, paths in zip(data["id"].tolist(), data["ego_paths"], strict=True)]})
    print(f"Frozen {len(data['id'])} crossing cases from five reconstructions", flush=True)


def private_oracle(data):
    # This is reached exclusively after the coordinates and both prediction arrays are locked.
    from world_gap_shift_scores import ego_state
    from world_pair_physics import library

    payload = read(INPUT / "private-labels.json")
    order = ext.input_names(read(INPUT / "blind-features.json")["menu_order"])
    if payload["world_order"] != list(base.WORLDS) or payload["features_sha256"] != digest(INPUT / "blind-features.json"):
        raise ValueError("Private targets point at another crossing feature freeze")
    index = [payload["action_order"].index(x) for x in order]
    rows = {r["id"]: r for r in payload["rows"]}
    if set(rows) != set(data["id"]):
        raise ValueError("Private crossing responses do not cover the full blind roster")
    if payload.get("manifest_sha256", digest(CROSSING_MANIFEST)) != digest(CROSSING_MANIFEST):
        raise ValueError("Private crossing manifest changed")
    original = {c["id"]: c for c in read(CROSSING_MANIFEST)["cases"]}
    _, pairs = library()
    truth, params, phases = [], [], []
    for j, ident in enumerate(data["id"].tolist()):
        row, case = rows[ident], original[ident]
        dimensions = row["actor_dimensions_wlh_m"]
        w, length, _ = dimensions
        if not np.array_equal(dimensions, pairs[case["pair_id"]]["added_actor"]["wlh_m"]):
            raise ValueError("Withheld actor dimensions differ from native HUGSIM source")
        gap = row["actor_start_g_m"]
        if gap != case["actor_start_g_m"] or row["phase"] != case["phase"]:
            raise ValueError("Crossing phase changed between withheld inputs and target labels")
        positive_speed = row.get("actor_speed_m_s", (-data["speeds"][j]).tolist())
        if not np.array_equal(positive_speed, -data["speeds"][j]):
            raise ValueError("Known intervention speeds do not match the withheld crossing world")
        ego = ego_state(case)
        travel = data["travel_yaw"][j]
        angle = ego[2] + travel + np.pi
        u, v = np.cos(angle), np.sin(angle)
        anchor = case["actor_anchor"]
        center = (np.asarray(anchor["xy_m"]) - np.asarray(case["intersection_world_xy_m"])) @ np.array([[u, -v], [v, u]])
        raw_diff = anchor["yaw_rad"] - (ego[2] + travel)
        yaw = float(np.arctan2(np.sin(raw_diff), np.cos(raw_diff)))
        if not np.allclose(case["intersection_local_xy_m"], data["crossing_a"][j], rtol=0, atol=base.EPS):
            raise ValueError("Lane origin at verification differs from public geometric input")
        params.append({"id": ident, "gap_m": float(center[0]), "width_m": w, "length_m": length,
                       "in_grid_bounds": bool(0 <= center[0] <= 100 and 1 <= length <= 15 and .5 <= w <= 4.5),
                       "source_lane_matches_assumption": bool(abs(center[0]-gap) <= base.EPS and abs(center[1]) <= base.EPS and abs(yaw) <= base.EPS),
                       "lateral_deviation_m": float(center[1]), "yaw_deviation_rad": yaw})
        phases.append(str(row["phase"]))
        truth.append(np.where(np.asarray(row["foreground_contact"])[:, index], base.HIT, base.SAFE))
    return np.asarray(truth), params, np.asarray(phases)


def non_monotone(data, geom):
    successes = []
    possible = 0
    for i, (paths, speeds, actor) in enumerate(zip(data["paths"], data["speeds"], geom, strict=True)):
        for w, speed in enumerate(speeds):
            for a, path in enumerate(paths[2:], 2):
                labels = base.contact_possible(path, speed, np.array([actor["length_m"] / 2]),
                                               np.array([actor["width_m"] / 2]), 0.0)[0]
                possible += 1
                hit_after = np.flatnonzero(labels)
                candidates = np.flatnonzero(~labels)
                if not len(hit_after) or not len(candidates) or candidates[0] >= hit_after[-1]:
                    continue
                first_safe = int(candidates[0])
                later_hit = int(hit_after[hit_after > first_safe][0])
                successes.append({"id": str(data["id"][i]), "world": base.WORLDS[w], "action": base.ACTIONS[a],
                                  "safe_smaller_g_m": float(base.GAPS[first_safe]), "hit_larger_g_m": float(base.GAPS[later_hit])})
    return {"world_action_probes": possible, "safe_then_contact_reversals": len(successes), "rows": successes}


def verify():
    lock = read(OUTPUT / "blind-lock.json")
    feature_file, pred_file = OUTPUT / "blind-features.npz", OUTPUT / "blind-predictions.npz"
    if (lock["status"] != "locked_without_target_labels" or lock["features_sha256"] != digest(feature_file)
            or lock["predictions_sha256"] != digest(pred_file) or lock["wide_support_sha256"] != digest(ext.PLAN)
            or lock["protocol_sha256"] != digest(PLAN) or any(digest(Path(p)) != h for p, h in lock["sources"].items())):
        raise ValueError("The blind crossing handoff changed")
    data, pred = base.load(feature_file), base.load(pred_file)
    truth, geom, phases = private_oracle(data)
    if not np.array_equal(truth[:, :, :2], data["probes"]):
        raise ValueError("The exposed crossing probes do not match the independent original labels")
    parity, true_timer = ext.time_true_geometry(data, geom, truth)
    if not parity.all():
        raise ValueError("Crossing-frame CPU SAT disagrees with the independent private label export")
    traces, teacher_timer = ext.matrices(data, pred, OUTPUT, truth=truth)
    result = base.summarize(data, pred, truth, parity, geom, traces)
    result["populations"]["all_crossings"] = result["populations"].pop("all195")
    result = ext.partition_metrics({**data, "phase": phases}, pred, truth, geom, traces, result)
    targets = np.arange(2, len(base.ACTIONS))
    indices = {"all": np.ones(len(phases), dtype=bool), **{n: phases == n for n in sorted(set(phases))}}
    result["threshold_and_phase"] = {k: {
        "cases": int(mask.sum()),
        "full_cross_2d": base.selective_counts(pred["prediction"], truth, mask, targets),
        "original_longitudinal_threshold": base.selective_counts(pred["longitudinal_threshold"], truth, mask, targets),
        "threshold_empty_compatible_cases": int((pred["longitudinal_compatible_cells"][mask] == 0).sum())}
        for k, mask in indices.items()}
    reversal = non_monotone(data, geom)
    save_json(OUTPUT / "nonmonotone-diagnostic.json", reversal)
    save_json(OUTPUT / "true-geometry-audit.json", {"rows": geom})
    save_arrays(OUTPUT / "verified-contacts.npz", id=data["id"], actions=np.asarray(base.ACTIONS), phase=phases,
                actual=truth, sat_matches_archive=parity)
    save_json(OUTPUT / "wall-clock.json", {"certificate_cpu": teacher_timer, "privileged_true_geometry_cpu": true_timer})
    result.update(nonmonotone_geometry_sha256=digest(OUTPUT / "nonmonotone-diagnostic.json"),
                  blind_lock_sha256=digest(OUTPUT / "blind-lock.json"), full_probe_only_sha256=digest(INPUT / "probe-only.json"))
    save_json(OUTPUT / "summary.json", result)
    save_json(OUTPUT / "acceptance.json", {"status": "accepted", "cases": len(phases), "reconstructions": len(set(data["group"])),
              "summary_sha256": digest(OUTPUT / "summary.json"), "student_access_acceptance_sha256": digest(OUTPUT / "visible-training/acceptance.json")})
    print(f"Verified {len(phases)} crossing cases, three query policies, and both hypotheses", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("freeze", "verify"))
    args = p.parse_args()
    ext.use_wide_grid()
    if args.stage == "freeze":
        freeze()
    else:
        verify()


if __name__ == "__main__":
    main()
