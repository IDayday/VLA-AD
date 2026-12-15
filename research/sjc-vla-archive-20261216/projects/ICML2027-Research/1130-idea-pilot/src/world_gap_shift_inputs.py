"""Design disjoint-state, continuous-gap source-model checks without reading policy outcomes."""

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from qwen_cohort import PILOT, digest, read
from world_action_menu import ego_at
from world_late_ramp_inputs import fingerprint, publish_frozen
from world_motion_design import moving_boxes
from world_motion_inputs import EXPOSURES, MANIFEST as OLD, WORLDS, archived_ego, normalize
from world_pair_physics import DT, OUT as PAIR_ROOT, ground_model, library, signed_margin
from world_view_inputs import require


ROOT = PILOT / "inputs/world-gap-shift"
MANIFEST = ROOT / "manifest.json"
SALT = "world-gap-shift-20261201-v1"
FOLDS = (3, 4)
STEPS = range(6, 21)
ROUTE_LIMIT_M = 5.0
SLOTS = 2
BOUNDS = {"gap": (10.0, 34.0), "slow": (0.3, 2.5), "fast": (3.5, 7.5)}


def hash_value(group, step, channel):
    return sha256(f"{SALT}:{channel}:{group}:{step}".encode()).hexdigest()


def draws(group, step):
    result = {}
    for name, (lo, hi) in BOUNDS.items():
        unit = (int(hash_value(group, step, name)[:14], 16) >> 3) / 2**53
        result[name] = lo + (hi - lo) * unit
    return result


def record_selection(parent, pair, world, old_steps, ego, step):
    group = parent["group"]
    order = hash_value(group, step, "order")
    parameters = draws(group, step)
    distances = {key: float(value) for key, value in parameters.items()}
    row = {"group": group, "fold": parent["fold"], "pair_id": pair["pair_id"], "decision_step": step,
           "order_sha256": order, "draws": distances, "status": "candidate"}
    if step in old_steps:
        return {**row, "status": "previous_decision_step"}, None
    if step >= len(ego):
        return {**row, "status": "after_clear_archive_stops"}, None
    actual = ego_at(world, ego, step)
    if actual is None or not 1.4 <= actual[3] <= 9.0 or abs(actual[4]) > 0.12:
        return {**row, "status": "outside_original_moving_straight_rule"}, None
    row.update({"ego_speed_m_s": float(actual[3]), "ego_steer_rad": float(actual[4])})
    direction = np.array([np.cos(actual[2]), np.sin(actual[2])])
    anchor = actual[:2] + parameters["gap"] * direction
    before = np.arange(-step, 1) * DT
    after = np.arange(round(4 / DT) + 1) * DT
    road, _, _ = ground_model(world["ground_parameters"])
    tree = cKDTree(np.column_stack((road[:, 2, 3], -road[:, 0, 3])))
    margins, historical_route, future_route = {}, {}, {}
    for label in WORLDS:
        dim = pair["added_actor"]["wlh_m"]
        history = moving_boxes(anchor, actual[2], dim, parameters[label], before)
        forecast = moving_boxes(anchor, actual[2], dim, parameters[label], after)
        margins[label] = float(min(signed_margin([*state["ego_box"][:2], state["ego_box"][6]], box)
                                   for state, box in zip(ego[:step + 1], history, strict=True)))
        historical_route[label] = float(tree.query(history[:, :2])[0].max())
        future_route[label] = float(tree.query(forecast[:, :2])[0].max())
    ego_focal_offset = float(tree.query(actual[:2])[0])
    row.update({"min_prefix_foreground_margin_m": min(margins.values()),
                "max_prefix_actor_route_offset_m": max(historical_route.values()),
                "max_4s_future_actor_route_offset_m_by_world": future_route,
                "ego_focal_route_offset_m": ego_focal_offset})
    reasons = []
    if min(margins.values()) <= 0:
        reasons.append("historical_actor_ego_contact")
    if max(historical_route.values()) > ROUTE_LIMIT_M:
        reasons.append("historical_actor_route_over_5m")
    if ego_focal_offset > ROUTE_LIMIT_M:
        reasons.append("focal_ego_route_over_5m")
    if reasons:
        return {**row, "status": "rejected_geometry", "reasons": reasons}, None
    ident = "gs-" + hash_value(group, step, "case")[:12]
    case = {"id": ident, "group": group, "fold": parent["fold"], "pair_id": pair["pair_id"],
            "decision_step": step, "disjoint_from_old_steps": sorted(old_steps),
            "exposure_steps": [step - offset for offset in EXPOSURES], "ego_states_prefix": ego[:step + 1],
            "gap_kind": "continuous", "gap_m": parameters["gap"], "history_profile": "constant",
            "speed_m_s": {label: parameters[label] for label in WORLDS},
            "actor_anchor": {"xy_m": anchor.tolist(), "yaw_rad": float(actual[2])},
            "min_prefix_foreground_margin_m": min(margins.values()),
            "max_prefix_road_offset_m": max(historical_route.values())}
    return {**row, "id": ident, "status": "eligible"}, case


def summarize(rows):
    if not rows:
        return None
    fields = ("ego_speed_m_s", "gap", "slow", "fast")
    z = np.asarray([[r["ego_speed_m_s"], *[r["draws"][k] for k in fields[1:]]] for r in rows])
    corr = np.corrcoef(z, rowvar=False)
    return {"count": len(rows), "fields": list(fields), "pearson": [[float(x) if np.isfinite(x) else None for x in v]
            for v in corr], "min_median_max": {f: list(map(float, np.quantile(z[:, i], [0, .5, 1])))
                                               for i, f in enumerate(fields)}}


def freeze():
    protocol = {"schema": 1, "design_salt": SALT, "source_folds": list(FOLDS), "steps": list(STEPS),
                "max_per_reconstruction": SLOTS, "uniform_draw_ranges_si": {k: list(v) for k, v in BOUNDS.items()},
                "draw_semantics": "Domain-separated SHA-256 uniforms keyed by original reconstruction and candidate input tick; exactly one draw per state.",
                "selection_semantics": "Rank each reconstruction by a separate hash. Take the first two available eligible different archive states after excluding every original decision step. No rerolls.",
                "prefix_constraints": {"clock_s": DT, "ego_speed_range_m_s": [1.4, 9.0], "ego_max_abs_steer_rad": 0.12,
                                       "min_foreground_margin_m_strict": 0.0, "max_route_distance_m": ROUTE_LIMIT_M},
                "future_route": "Report the diagnostic over four seconds without selecting by any future utility or action.",
                "sources": [fingerprint(p) for p in (OLD, PAIR_ROOT / "worlds.json", PAIR_ROOT / "pairs.json")]}
    publish_frozen(ROOT / "protocol.json", protocol)
    worlds, pairs = library()
    groups = defaultdict(list)
    for row in read(OLD)["cases"]:
        if row["fold"] in FOLDS:
            groups[row["group"]].append(row)
    accepted, audited = [], []
    for group, parents in sorted(groups.items()):
        require(len({p["pair_id"] for p in parents}) == 1, "A reconstruction unexpectedly has multiple strict source pairs")
        parent = parents[0]
        pair = pairs[parent["pair_id"]]
        world = worlds[pair["world_indices"][0]]
        ego, _, archive, _ = archived_ego(pair["control"])
        old_steps = {p["decision_step"] for p in parents}
        accepted_in_group = 0
        for step in sorted(STEPS, key=lambda j: hash_value(group, j, "order")):
            row, case = record_selection(parent, pair, world, old_steps, ego, step)
            if case is not None:
                if accepted_in_group < SLOTS:
                    normalized = normalize(case)
                    require(normalized["actor_boxes_prefix"]["slow"][-1] == normalized["actor_boxes_prefix"]["fast"][-1]
                            and normalized["source"] == archive, "Geometry or original clear archive changed")
                    row["status"] = "accepted"
                    accepted.append({**case, "source": archive})
                    accepted_in_group += 1
                else:
                    row["status"] = "eligible_after_two_case_quota"
            audited.append(row)
    require(len({v["id"] for v in accepted}) == len({(v["group"], v["decision_step"]) for v in accepted}) == len(accepted),
            "Duplicate test state")
    used = [r for r in audited if r["status"] == "accepted"]
    groups_used = Counter(r["group"] for r in used)
    occupied = Counter(groups_used[group] for group in groups)
    summary = {
        "source_groups": len(groups), "source_groups_by_fold": dict(Counter(str(v[0]["fold"]) for v in groups.values())),
        "accepted_count": len(accepted), "groups_by_acceptance_count": {str(key): value for key, value in sorted(occupied.items())},
        "statuses": dict(Counter(r["status"] for r in audited)),
        "geometry_rejection_reasons": dict(Counter(reason for r in audited for reason in r.get("reasons", []))),
        "accepted_distribution": summarize(used),
        "before_geometry_screen_distribution": summarize([row for row in audited if "ego_speed_m_s" in row]),
        "accepted_4s_actor_diagnostic_over_5m": sum(max(r["max_4s_future_actor_route_offset_m_by_world"].values())
                                                   > ROUTE_LIMIT_M for r in used),
        "min_accepted_prefix_margin_m": min(r["min_prefix_foreground_margin_m"] for r in used),
        "max_accepted_prefix_actor_route_offset_m": max(r["max_prefix_actor_route_offset_m"] for r in used),
    }
    audit = ROOT / "cpu-preflight.json"
    publish_frozen(audit, {**summary, "all_ranked_attempts": audited})
    publish_frozen(MANIFEST, {"schema": 1, "source_folds": list(FOLDS), "protocol_sha256": digest(ROOT/"protocol.json"),
                              "cpu_preflight_sha256": digest(audit), "cases": accepted})
    print(summary, flush=True)


def load_cases(requested=None):
    manifest = read(MANIFEST)
    protocol = ROOT / "protocol.json"
    require(manifest["protocol_sha256"] == digest(protocol)
            and manifest["cpu_preflight_sha256"] == digest(ROOT / "cpu-preflight.json"), "Design audit changed")
    for item in read(protocol)["sources"]:
        require(digest(Path(item["path"])) == item["sha256"], "Original input manifest changed")
    cases = manifest["cases"]
    if requested:
        require(set(requested) <= {case["id"] for case in cases}, "Requested state is outside the frozen test")
        cases = [case for case in cases if case["id"] in requested]
    resolved = [normalize(case) for case in cases]
    require(all(frozen["source"] == case["source"] for frozen, case in zip(cases, resolved, strict=True)),
            "An archived clear rollout changed after the design was frozen")
    return resolved


if __name__ == "__main__":
    freeze()
