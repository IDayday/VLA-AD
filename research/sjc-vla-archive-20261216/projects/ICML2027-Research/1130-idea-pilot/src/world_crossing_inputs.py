"""Freeze the native-YAML crossing-lane stress test and its exclusion accounting."""

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from qwen_cohort import PILOT, digest, read
from world_action_menu import clear_trace, grouped_splits
from world_late_ramp_inputs import fingerprint, publish_frozen
from world_motion_design import choose_approach, moving_boxes
from world_motion_inputs import EXPOSURES, WORLDS, archived_ego, normalize
from world_pair_physics import DT, OUT as PAIR_ROOT, actor_states, ground_model, ground_y, library, signed_margin
from world_view_inputs import require


ROOT = PILOT / "inputs/world-crossing"
MANIFEST = ROOT / "manifest.json"
SALT = "world-crossing-20261201-v1"
PHASE_BANDS = {"near": [4., 6.], "mid": [7., 10.], "far": [11., 14.]}
SPEED_BANDS = {"slow": [.8, 2.5], "fast": [3.5, 7.]}


def key(*parts):
    return sha256(":".join([SALT, *parts]).encode()).hexdigest()


def uniform(bounds, *parts):
    lo, hi = bounds
    unit = (int(key(*parts)[:14], 16) >> 3) / 2**53
    return lo + (hi - lo) * unit


def direction(yaw):
    return np.array([np.cos(yaw), np.sin(yaw)])


def support(frame, traffic, origin, axis):
    source = traffic["sample_slots"][0][0]["trace_file"]
    trace = clear_trace(source)
    centers = actor_states(traffic, np.arange(len(trace)))[:, 0, :2]
    along = (centers - origin) @ axis
    across = (centers - origin) @ np.array([-axis[1], axis[0]])
    return {"archived_trace_path": source, "archived_trace_sha256": digest(Path(source)),
            "archive_ticks": len(trace), "original_actor_s_range_m": [float(along.min()), float(along.max())],
            "original_actor_cross_track_abs_max_m": float(np.abs(across).max()),
            "original_yaml_actor_s_m": -frame["actor_intersection_line_s_m"],
            "regional_evidence_scope": "Native YAML direction and recorded actor line support. The original stationary actor supplies one point."}


def choose_lanes(worlds, pairs):
    strict = [p for p in pairs.values() if p["classification"] == "empty_vs_single" and p["config_exact"]
              and not p["exclusion_reasons"] and p["added_actor"]["planner"] == "ConstantPlanner"]
    require(len(strict) == 196, "Native crossing scan changed its strict world bank")
    groups = grouped_splits({p["reconstruction"] for p in strict})
    qualified, statuses = defaultdict(list), Counter()
    for pair in strict:
        clear, traffic = [worlds[j] for j in pair["world_indices"]]
        approach = choose_approach(clear)
        if approach is None:
            statuses["no_native_approach"] += 1
            continue
        step, ego, _ = approach
        a, b, height, yaw, original_speed = pair["added_actor"]["yaml_ab_height_yaw_speed"]
        u, v = direction(ego[2]), direction(yaw)
        angle = float(np.rad2deg(np.arccos(np.clip(abs(u @ v), 0, 1))))
        if angle <= 25.:
            statuses["crossing_angle_at_most_25_deg"] += 1
            continue
        original = np.array([b, -a])
        tau_ego, tau_actor = np.linalg.solve(np.column_stack((u, -v)), original - ego[:2])
        if not 5. <= tau_ego <= 45.:
            statuses["intersection_not_5_to_45_m_ahead"] += 1
            continue
        point = ego[:2] + tau_ego * u
        require(np.allclose(point, original + tau_actor * v, atol=1e-10), "Analytic native crossing lines do not meet")
        group = pair["reconstruction"]
        lane = {"pair_id": pair["pair_id"], "group": group, "fold": groups[group], "actor_yaw_world_rad": float(yaw),
                "decision_step": step, "ego_state": ego.tolist(), "actor_original_xy_m": original.tolist(),
                "intersection_world_xy_m": point.tolist(), "ego_intersection_range_m": float(tau_ego),
                "actor_intersection_line_s_m": float(tau_actor), "crossing_angle_deg": angle,
                "actor_initial_yaml_mount_m": height, "actor_initial_yaml_speed_m_s": original_speed,
                "clear_scenario": clear["scenario"], "traffic_scenario": traffic["scenario"],
                "source_yaml": traffic["yaml"], "rank_sha256": key("lane-selection", group, pair["pair_id"]),
                "ground_model": fingerprint(Path(clear["ground_parameters"]))}
        lane["archived_lane_support"] = support(lane, traffic, point, v)
        qualified[group].append(lane)
        statuses["qualified_native_lane"] += 1
    return dict(qualified), dict(statuses)


def build_phase(lane, phase, bounds, worlds, pairs):
    pair_id, group = lane["pair_id"], lane["group"]
    pair = pairs[pair_id]
    clear = worlds[pair["world_indices"][0]]
    chosen = lane["decision_step"]
    archived, _, archive, _ = archived_ego(pair["control"])
    ego = archived[:chosen + 1]
    require(len(ego) == chosen + 1 and np.array_equal(ego[-1]["ego_box"][:2], lane["ego_state"][:2]),
            "Selected crossing approach is not the audited clear source")
    point = np.asarray(lane["intersection_world_xy_m"])
    yaw = lane["actor_yaw_world_rad"]
    axis = direction(yaw)
    gap = uniform(bounds, "phase-gap", group, pair_id, phase)
    speeds = {w: uniform(SPEED_BANDS[w], "phase-speed", group, pair_id, phase, w) for w in WORLDS}
    anchor = point - gap * axis
    t = np.arange(-chosen, 17) * DT
    poses, ground_height, _ = ground_model(clear["ground_parameters"])
    tree = cKDTree(np.column_stack((poses[:-1, 2, 3], -poses[:-1, 0, 3])))
    lane_a, lane_b = lane["archived_lane_support"]["original_actor_s_range_m"]
    dimensions = pair["added_actor"]["wlh_m"]
    contact, support_by_world = {}, {}
    for w in WORLDS:
        boxes = moving_boxes(anchor, yaw, dimensions, speeds[w], t)
        along = (boxes[:, :2] - point) @ axis
        lateral = (boxes[:, :2] - point) @ np.array([-axis[1], axis[0]])
        require(np.max(np.abs(lateral)) < 1e-9, "Injected traffic moved off its native YAML line")
        height = np.array([ground_y(-y, x, poses[:-1]) + ground_height for x, y in boxes[:, :2]])
        require(np.isfinite(height).all(), "No finite native road height")
        contact[w] = float(min(signed_margin([*row["ego_box"][:2], row["ego_box"][6]], box)
                               for row, box in zip(ego, boxes[:chosen + 1], strict=True)))
        support_by_world[w] = {
            "injected_line_s_range_m": [float(along.min()), float(along.max())],
            "max_extension_before_original_observed_m": float(max(0, lane_a - along.min())),
            "max_extension_after_original_observed_m": float(max(0, along.max() - lane_b)),
            "hugsim_native_ground_elevation_range_m": [float(-height.max()), float(-height.min())],
            "max_distance_to_ground_model_camera_anchor_m": float(tree.query(boxes[:, :2])[0].max()),
        }
    focal_yaw = lane["ego_state"][2]
    c, s = direction(focal_yaw)
    ego_rotation = np.array([[c, -s], [s, c]])
    local_point = (point - np.array(lane["ego_state"][:2])) @ ego_rotation
    local_yaw = float(np.arctan2(np.sin(yaw - focal_yaw), np.cos(yaw - focal_yaw)))
    ident = "xc-" + key("case", group, pair_id, phase)[:12]
    record = {"id": ident, "group": group, "fold": lane["fold"], "pair_id": pair_id, "phase": phase,
              "actor_start_g_m": gap, "speed_m_s": speeds, "min_prefix_foreground_margin_m_by_world": contact,
              "ground_and_lane_support_by_world": support_by_world,
              "reason": None if min(contact.values()) > 0 else "historical_actor_ego_contact"}
    case = {"id": ident, "group": group, "fold": lane["fold"], "pair_id": pair_id, "phase": phase,
            "decision_step": chosen, "ego_states_prefix": ego, "exposure_steps": [chosen - j for j in EXPOSURES],
            "gap_kind": "crossing", "history_profile": "constant", "actor_start_g_m": gap,
            "intersection_local_xy_m": local_point.tolist(), "actor_travel_yaw_local_rad": local_yaw,
            "intersection_world_xy_m": point.tolist(), "actor_anchor": {"xy_m": anchor.tolist(), "yaw_rad": yaw},
            "speed_m_s": speeds, "source": archive, "lane_rank_sha256": lane["rank_sha256"]}
    if record["reason"] is not None:
        return record, None
    fixed = normalize(case)
    require(fixed["source"] == archive and fixed["actor_boxes_prefix"]["slow"][-1] == fixed["actor_boxes_prefix"]["fast"][-1],
            "Native planned anchor or attached source changed")
    return record, case


def freeze():
    protocol = {"schema": 1, "salt": SALT, "angle_threshold_deg_strict": 25., "intersection_ahead_m": [5., 45.],
                "source_data": [fingerprint(PAIR_ROOT / name) for name in ("worlds.json", "pairs.json")],
                "lane_selection": "Hash-select one of all strict qualified native source templates per physical reconstruction.",
                "phase_bands_m": [[name, band] for name, band in PHASE_BANDS.items()], "speed_bands_m_s": SPEED_BANDS,
                "one_draw_per_phase_no_replacements": True, "native_step_s": DT,
                "ground_model": "Original native ground parameter file; report lane more than ego route proximity, without rejecting crossing lateral position.",
                "output_access": "Public teacher receives A_local, actor travel yaw, preset intervention speeds and fixed probes. Phase, actor start g, dimensions and targets stay private."}
    publish_frozen(ROOT / "protocol.json", protocol)
    worlds, pairs = library()
    options, statuses = choose_lanes(worlds, pairs)
    require(len(options) == 5 and sum(map(len, options.values())) == 8, "Native crossing lane scope differs from the prior count")
    lanes = {group: sorted(choices, key=lambda z: z["rank_sha256"]) for group, choices in sorted(options.items())}
    records, accepted = [], []
    for choices in lanes.values():
        for phase, bounds in PHASE_BANDS.items():
            record, case = build_phase(choices[0], phase, bounds, worlds, pairs)
            records.append(record)
            if case is not None:
                accepted.append(case)
    summary = {"scanned_strict_pairs": sum(statuses.values()), "scan_statuses": statuses,
               "candidate_templates": sum(map(len, lanes.values())), "selected_reconstructions": len(lanes),
               "attempted_phases": len(records), "accepted_phases": len(accepted),
               "accepted_reconstructions": len({row["group"] for row in accepted}),
               "rejection_reasons": dict(Counter(r["reason"] for r in records if r["reason"] is not None))}
    audit = ROOT / "cpu-preflight.json"
    publish_frozen(audit, {**summary, "lanes_first_selected": lanes, "all_attempts": records})
    publish_frozen(MANIFEST, {"schema": 1, "protocol_sha256": digest(ROOT / "protocol.json"),
                              "cpu_preflight_sha256": digest(audit), "cases": accepted})
    print(summary, flush=True)


def load_cases(requested=None):
    data = read(MANIFEST)
    require(data["protocol_sha256"] == digest(ROOT / "protocol.json")
            and data["cpu_preflight_sha256"] == digest(ROOT / "cpu-preflight.json"), "Frozen crossing audit changed")
    for item in read(ROOT / "protocol.json")["source_data"]:
        require(digest(Path(item["path"])) == item["sha256"], "Original native lane sources changed")
    templates = data["cases"]
    if requested:
        require(set(requested) <= {r["id"] for r in templates}, "Requested route is outside the frozen crossing board")
        templates = [r for r in templates if r["id"] in requested]
    cases = [normalize(template) for template in templates]
    require(all(case["source"] == master["source"] for case, master in zip(cases, templates, strict=True)),
            "Archived crossing ego source changed after freeze")
    return cases


if __name__ == "__main__":
    freeze()
