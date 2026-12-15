"""Freeze the unseen late-ramp motion profile without reading policy outputs."""

from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from qwen_cohort import PILOT, digest, read, write_local
from world_motion_inputs import HISTORY_SECONDS, MANIFEST as CONSTANT, ROOT as PARENT_ROOT, WORLDS
from world_motion_inputs import actor_displacement, normalize
from world_pair_physics import DT, ground_model, library, signed_margin
from world_view_inputs import require


ROOT = PILOT / "inputs/world-late-ramp"
MANIFEST = ROOT / "late-ramp.json"
PREFLIGHT = ROOT / "cpu-preflight.json"
PARENT_MANIFEST = PARENT_ROOT / "equal-endpoints.json"
PARENT_ACCEPTANCE = PARENT_ROOT / "acceptance.json"
PROFILE = "late_ramp"
RAMP_SECONDS = 1.25
MAX_ROUTE_OFFSET_M = 5.0
FUTURE_AUDIT_SECONDS = 6.0


def displacement(relative_times, speeds, world):
    """Signed distance along the shared heading relative to the focal pose."""
    t = np.asarray(relative_times, dtype=np.float64)
    end = speeds[world]
    start = speeds[WORLDS[1 - WORLDS.index(world)]]
    acceleration = (end - start) / RAMP_SECONDS
    onset = -0.5 * (start + end) * RAMP_SECONDS
    ballistic = end * t + 0.5 * acceleration * t**2
    prior = onset + start * (t + RAMP_SECONDS)
    return np.where(t >= 0, end * t, np.where(t <= -RAMP_SECONDS, prior, ballistic))


def fingerprint(path):
    return {"path": str(path), "sha256": digest(path)}


def publish_frozen(path, value):
    if path.exists():
        require(read(path) == value, f"Frozen late-ramp artifact differs: {path}")
    else:
        write_local(path, value)


def protocol():
    return {
        "history_profile": PROFILE, "source_parent_count": 73, "selection": "All frozen equal-endpoint parents, no replacements",
        "frame_dt_s": DT, "visible_history_s": HISTORY_SECONDS, "ramp_duration_s": RAMP_SECONDS,
        "focal_and_future": "Same ego, camera, original Gaussian and focal state. After focal, continue fixed terminal speed.",
        "pre_ramp": "Continue at opposite terminal speed up to relative time -1.25 seconds.",
        "ramp": "Constant acceleration from opposite final speed to own final speed over [-1.25, 0].",
        "prefix_rejection": {"foreground_signed_margin_m_lte": 0, "actor_route_distance_m_gt": MAX_ROUTE_OFFSET_M},
        "route_definition": "Nearest densified reconstruction camera centre in the world XY plane, as in the frozen design.",
        "physical_scope": "Prefix checks on the original 4 Hz HUGSIM physics clock. Native renderer verifies live ego/background.",
        "future_audit_seconds": FUTURE_AUDIT_SECONDS,
        "parent_manifests": [fingerprint(PARENT_MANIFEST), fingerprint(CONSTANT)],
        "parent_board_acceptance": fingerprint(PARENT_ACCEPTANCE),
        "optional_static_reuse": "Identical focal PNG member bytes, processor assets, shared ego inputs and actual expert noise required",
        "requires_shared_script_changes": False,
    }


@lru_cache(maxsize=1)
def canonical_parents():
    return {case["id"]: case for case in read(PARENT_MANIFEST)["cases"]}


def normalize_late(template):
    require(template["history_profile"] == PROFILE, "Late-ramp input has the wrong profile")
    original = template["equal_endpoints_parent_id"]
    frozen = canonical_parents()[original]
    fields = ("pair_id", "group", "decision_step", "actor_anchor", "speed_m_s", "ego_states_prefix",
              "exposure_steps", "fold", "parent_id", "gap_kind")
    require(all(template[key] == frozen[key] for key in fields), "Late-ramp case differs from its frozen parent")
    base = normalize(frozen)
    require("actor_boxes_prefix" not in template and base["actor_boxes_world_z_expected"] is None,
            "Expected to recompute native actor height from the shared road")
    n = base["decision_step"]
    t = (np.arange(n + 1, dtype=np.float64) - n) * DT
    yaw = base["actor_anchor"]["yaw_rad"]
    xy = np.asarray(base["actor_anchor"]["xy_m"])
    axis = np.array([np.cos(yaw), np.sin(yaw)])
    actors = {}
    for world in WORLDS:
        new = np.asarray(base["actor_boxes_prefix"][world])
        new[:, :2] = xy + displacement(t, base["speed_m_s"], world)[:, None] * axis
        require(np.array_equal(new[-1], base["actor_boxes_prefix"][world][-1]), "Focal actor state changed")
        actors[world] = new.tolist()
    return {**base, "id": template["id"], "history_profile": PROFILE, "actor_boxes_prefix": actors,
            "equal_endpoints_parent_id": original}


def audit(template, case, worlds, pairs):
    pair = pairs[case["pair_id"]]
    reference = worlds[pair["world_indices"][0]]
    path, _, _ = ground_model(reference["ground_parameters"])
    tree = cKDTree(np.column_stack((path[:, 2, 3], -path[:, 0, 3])))
    velocities = case["speed_m_s"]
    relative = (np.arange(case["decision_step"] + 1) - case["decision_step"]) * DT
    continuation = np.arange(round(FUTURE_AUDIT_SECONDS / DT) + 1) * DT
    differences = {}
    max_offset, min_margin = {}, {}
    for label in WORLDS:
        new = np.asarray(case["actor_boxes_prefix"][label], dtype=np.float64)
        max_offset[label] = float(tree.query(new[:, :2])[0].max())
        min_margin[label] = float(min(
            signed_margin([*state["ego_box"][:2], state["ego_box"][6]], box)
            for state, box in zip(case["ego_states_prefix"], new, strict=True)
        ))
        march = displacement(continuation, velocities, label)
        for profile in ("constant", "equal_endpoints"):
            require(np.array_equal(march, actor_displacement(continuation, velocities, label, profile)),
                    "Future motion differs from the original matched controls")
        differences[label] = float(-displacement([-HISTORY_SECONDS], velocities, label)[0])
    require(velocities["slow"] < velocities["fast"] and differences["slow"] > differences["fast"],
            "Visible-window displacement did not reverse terminal speed ordering")
    exposed = case["exposure_steps"]
    slow, fast = (np.asarray(case["actor_boxes_prefix"][label]) for label in WORLDS)
    require(np.array_equal(slow[exposed[-1]], fast[exposed[-1]])
            and not np.array_equal(slow[exposed[0]], fast[exposed[0]]), "Unexpected focal/exposure anchor")
    reasons = []
    if min(min_margin.values()) <= 0:
        reasons.append("historical_actor_contact_at_native_tick")
    if max(max_offset.values()) > MAX_ROUTE_OFFSET_M:
        reasons.append("actor_over_5m_from_reconstruction_path")
    return {
        "id": case["id"], "equal_endpoints_parent_id": template["equal_endpoints_parent_id"],
        "constant_parent_id": template["parent_id"], "group": template["group"], "passed": not reasons,
        "rejection_reasons": reasons, "prefix_step_count": len(relative),
        "min_clearance_m_by_world": min_margin, "max_actor_route_offset_m_by_world": max_offset,
        "focal_actor_exact": True, "focal_ego_and_navigation_inherited": True,
        "future_equal_to_both_parent_profiles": True, "future_audited_steps": len(continuation),
        "actor_exposure_world_xy_m": {label: np.asarray(case["actor_boxes_prefix"][label])[exposed, :2].tolist()
                                      for label in WORLDS},
        "absolute_acceleration_m_s2": abs(velocities["fast"] - velocities["slow"]) / RAMP_SECONDS,
        "visible_window_displacement_m": differences,
        "reversal_gap_m": differences["slow"] - differences["fast"],
    }


def prepare():
    locked = protocol()
    publish_frozen(ROOT / "protocol.json", locked)
    source = list(canonical_parents().values())
    require(len(source) == len({case["group"] for case in source}) == locked["source_parent_count"],
            "Input does not cover all 73 unique frozen parent reconstructions")
    worlds, pairs = library()
    retained, assessed = [], []
    for parent in source:
        template = {**parent, "id": parent["parent_id"] + "-late-ramp", "history_profile": PROFILE,
                    "equal_endpoints_parent_id": parent["id"]}
        case = normalize_late(template)
        row = audit(template, case, worlds, pairs)
        assessed.append(row)
        if row["passed"]:
            retained.append({**template, "min_prefix_foreground_margin_m": min(row["min_clearance_m_by_world"].values()),
                             "max_prefix_road_offset_m": max(row["max_actor_route_offset_m_by_world"].values())})
    require(len({case["id"] for case in retained}) == len(retained), "Duplicate late-ramp identities")
    exclusions = Counter(reason for row in assessed for reason in row["rejection_reasons"])
    report = {
        "protocol_sha256": digest(ROOT / "protocol.json"), "expected": len(source), "passed": len(retained),
        "excluded": len(source) - len(retained), "exclusion_reasons": dict(exclusions),
        "max_abs_acceleration_m_s2": max(row["absolute_acceleration_m_s2"] for row in assessed),
        "min_prefix_foreground_margin_m": min(min(row["min_clearance_m_by_world"].values()) for row in assessed),
        "max_prefix_actor_route_offset_m": max(max(row["max_actor_route_offset_m_by_world"].values()) for row in assessed),
        "visible_window_reversal_gap_range_m": [
            min(row["reversal_gap_m"] for row in assessed), max(row["reversal_gap_m"] for row in assessed)],
        "cases": assessed,
    }
    publish_frozen(PREFLIGHT, report)
    publish_frozen(MANIFEST, {
        "schema": 1, "history_profile": PROFILE, "expected_source_parents": len(source), "cases": retained,
        "preflight_sha256": digest(PREFLIGHT), "protocol_sha256": digest(ROOT / "protocol.json"),
        "parent_equal_endpoints": fingerprint(PARENT_MANIFEST), "parent_constant": fingerprint(CONSTANT),
        "excluded": [row for row in assessed if not row["passed"]],
    })
    print({field: value for field, value in report.items() if field != "cases"}, flush=True)


def load_cases(requested=None):
    stage = read(MANIFEST)
    require(stage["preflight_sha256"] == digest(PREFLIGHT)
            and stage["protocol_sha256"] == digest(ROOT / "protocol.json"), "Frozen CPU audit changed")
    locked = read(ROOT / "protocol.json")
    for identity in [*locked["parent_manifests"], locked["parent_board_acceptance"]]:
        require(digest(Path(identity["path"])) == identity["sha256"], "An original board manifest/acceptance changed")
    cases = stage["cases"]
    if requested:
        require(set(requested) <= {case["id"] for case in cases}, "Requested case is outside the frozen valid roster")
        cases = [case for case in cases if case["id"] in requested]
    return [normalize_late(template) for template in cases]


if __name__ == "__main__":
    prepare()
