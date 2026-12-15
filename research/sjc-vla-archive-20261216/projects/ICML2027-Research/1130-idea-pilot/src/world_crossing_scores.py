"""Blind action features and private 4 Hz crossing geometry targets."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from build_candidate_bank import write_npz
from native_il_action_menu import localize, three_action_outcomes
from qwen_cohort import PILOT, digest, read
from world_crossing_inputs import ROOT, MANIFEST
from world_gap_shift_scores import ALL_NAMES, FIXED_NAMES, IL_NAMES, RL_NAMES, TIMES, ego_state
import world_gap_shift_scores as menus
from world_late_ramp_inputs import publish_frozen
from world_motion_design import moving_boxes
from world_motion_inputs import WORLDS
from world_pair_physics import DT, library, rollout_ego
from world_view_inputs import require


OUT = PILOT / "results/world-crossing"
FEATURES = OUT / "blind-features.json"
FEATURE_LOCK = OUT / "blind-features-lock.json"
CONTROL_NAMES = (*FIXED_NAMES, *IL_NAMES, *RL_NAMES)
CONTROL_INDEX = np.array([ALL_NAMES.index(name) for name in CONTROL_NAMES])
CONTROLS = OUT / "numeric-controls"


def rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def scores(case, features, pairs, roster):
    path = np.asarray([r["local_xy_yaw_17"] for r in features], dtype=np.float64)
    nominal = np.asarray([r["nominal_metres"] for r in features])
    require(path.shape == (len(roster), 17, 3) and np.isfinite(path).all() and np.count_nonzero(path[:, 0]) == 0
            and [r["name"] for r in features] == list(roster), "Frozen action trajectory alignment changed")
    ego = ego_state(case)
    gate = np.asarray(case["intersection_local_xy_m"])
    phi = case["actor_travel_yaw_local_rad"]
    g = case["actor_start_g_m"]
    upstream = phi + np.pi
    dimensions = pairs[case["pair_id"]]["added_actor"]["wlh_m"]
    direct = np.asarray(case["actor_anchor"]["xy_m"])
    heading = case["actor_anchor"]["yaw_rad"]
    gate_world = np.asarray(case["intersection_world_xy_m"])
    require(np.allclose(gate_world, gate @ rotation(ego[2]).T + ego[:2], atol=1e-10)
            and np.allclose(direct, (gate + g * rotation(upstream)[:, 0]) @ rotation(ego[2]).T + ego[:2], atol=1e-10)
            and np.isclose(np.cos(heading - ego[2] - phi), 1, atol=1e-10), "Known crossing axis does not match the native intervention")
    lane_path = np.concatenate(((path[..., :2] - gate) @ rotation(upstream), (path[..., 2] - upstream)[..., None]), axis=-1)
    world_path = np.concatenate((path[..., :2] @ rotation(ego[2]).T + ego[:2], (path[..., 2] + ego[2])[..., None]), axis=-1)
    boxes = [moving_boxes(direct, heading, dimensions, case["speed_m_s"][w], TIMES) for w in WORLDS]
    canonical_boxes = [moving_boxes(np.asarray([g, 0.]), np.pi, dimensions, case["speed_m_s"][w], TIMES) for w in WORLDS]
    dist, hit, first, clear, outcome = three_action_outcomes(world_path, boxes, nominal[0])
    d2, hit2, first2, clear2, outcome2 = three_action_outcomes(lane_path, canonical_boxes, nominal[0])
    require(np.allclose(dist, nominal, atol=1e-10) and np.allclose(d2, nominal, atol=1e-10)
            and np.array_equal(hit, hit2) and np.array_equal(first, first2)
            and np.allclose(clear, clear2, atol=1e-10) and np.allclose(outcome, outcome2, atol=1e-9),
            "Independent world SAT and rotating to the public crossing axis disagree")
    return {"id": case["id"], "group": case["group"], "fold": case["fold"], "phase": case["phase"],
            "actor_start_g_m": g, "actor_dimensions_wlh_m": dimensions, "reference_proceed_metres": float(nominal[0]),
            "foreground_contact": hit.tolist(), "first_contact_step": first.tolist(), "minimum_separation_m": clear.tolist(),
            "score_pp_of_nominal_proceed": outcome.tolist()}


def evaluate(cases, probes_only):
    lock = read(FEATURE_LOCK)
    require(lock["features_sha256"] == digest(FEATURES) and lock["manifest_sha256"] == digest(MANIFEST),
            "Missing or changed blind crossing candidate feature file")
    roster = FIXED_NAMES if probes_only else ALL_NAMES
    paths = {}
    for row in read(FEATURES)["rows"]:
        if row["name"] in roster:
            paths.setdefault(row["id"], []).append(row)
    require(set(paths) == {r["id"] for r in lock["states"] if r["status"] == "complete"},
            "Physical crossing evaluation denominator differs from blind coverage")
    _, pairs = library()
    output = []
    for case in cases:
        if case["id"] not in paths:
            continue
        score = scores(case, paths[case["id"]], pairs, roster)
        if probes_only:
            score = {key: score[key] for key in ("id", "group", "fold")} | {
                "dataset": case["group"].split("/", maxsplit=1)[0],
                "intersection_local_xy_m": case["intersection_local_xy_m"],
                "actor_travel_yaw_local_rad": case["actor_travel_yaw_local_rad"],
                "speed_m_s": case["speed_m_s"], "contact": score["foreground_contact"],
            }
        output.append(score)
    configuration = {"features_sha256": lock["features_sha256"], "manifest_sha256": lock["manifest_sha256"],
                     "world_order": list(WORLDS), "action_order": list(roster), "rows": output}
    if probes_only:
        target = OUT / "probe-only.json"
        configuration["schema"] = "world_crossing_fixed_feedback_v1"
    else:
        target = OUT / "private-labels.json"
        configuration.update({"schema": "world_crossing_crossed_foreground_v1", "time_s": TIMES.tolist(),
                              "step_no_contact": -1, "scopes": "Crossing lead-car SAT only. No background or closed-loop safety outcome.",
                              "world_vs_upstream_axis_sat_agreement": "All included cells; first contacts exact"})
    publish_frozen(target, configuration)
    print(f"Published {target.name} for {len(output)} crossing cases", flush=True)


def run_features(cases, follow):
    original_code = menus.feature_code
    original_deployment = menus.deployment_tracks

    def deployment_with_numeric_controls(case, static, render):
        applied = []

        def capture(ego, controls):
            applied.append(np.asarray(controls, dtype=np.float64).copy())
            return rollout_ego(ego, controls)

        with patch.object(menus, "rollout_ego", capture):
            rows = original_deployment(case, static, render)
        require(len(applied) == len(ALL_NAMES), "Did not capture the controls used by each provided path")
        state, controls = ego_state(case), np.asarray(applied)[CONTROL_INDEX]
        reference = {"id": np.array(case["id"]), "names": np.asarray(CONTROL_NAMES), "controls": controls,
                     "ego_world_xy_yaw_speed_steer": state, "dt_s": np.array(DT),
                     "frames_sha256": np.array(static["frames_sha256"])}
        target = CONTROLS / f"{case['id']}.npz"
        if target.exists():
            with np.load(target, allow_pickle=False) as saved:
                require(all(np.array_equal(saved[key], values) for key, values in reference.items()),
                        "A captured crossing control changed without any new inputs")
        else:
            write_npz(target, **reference)
        return rows

    with patch.multiple(menus, OUT=OUT, MANIFEST=MANIFEST, ROOT=ROOT, RENDERED=ROOT / "rendered", FEATURES=FEATURES,
                        FEATURE_LOCK=FEATURE_LOCK, deployment_tracks=deployment_with_numeric_controls,
                        feature_code=lambda: {**original_code(), Path(__file__).name: digest(Path(__file__))}):
        menus.generate_features(cases, follow)
    if FEATURES.is_file():
        lock_controls()


def lock_controls():
    lock = read(FEATURE_LOCK)
    require(lock["features_sha256"] == digest(FEATURES), "Blind feature file changed after release")
    active = {r["id"] for r in lock["states"] if r["status"] == "complete"}
    features = {(r["id"], r["name"]): r["local_xy_yaw_17"] for r in read(FEATURES)["rows"]}
    checked = {}
    for case_id in sorted(active):
        p = CONTROLS / f"{case_id}.npz"
        with np.load(p, allow_pickle=False) as pack:
            U, initial = pack["controls"], pack["ego_world_xy_yaw_speed_steer"]
            require(pack["names"].tolist() == list(CONTROL_NAMES) and U.shape == (7, 16, 2)
                    and U.dtype == np.float64 and np.isfinite(U).all(), "Original numeric control scope changed")
            require(all(np.array_equal(localize(rollout_ego(initial, u), initial), features[case_id, name])
                        for name, u in zip(CONTROL_NAMES, U, strict=True)), "Numeric commands do not replay blind XY/yaw")
        checked[case_id] = digest(p)
    receipt = {"cases": len(checked), "features_sha256": lock["features_sha256"], "actions": list(CONTROL_NAMES),
               "native_dt_s": DT, "control_columns": ["acceleration_m_s2", "steer_rate_right_rad_s"],
               "exogenous_worlds_share_one_numerical_array": True, "replayed_blind_paths": "bitwise identical",
               "sha256_by_case": checked}
    publish_frozen(OUT / "numeric-controls-lock.json", receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("features", "probes", "labels"))
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    cases = read(MANIFEST)["cases"]
    if args.stage == "features":
        run_features(cases, args.follow)
    else:
        require(not args.follow, "Evaluate only the full frozen blind crossing coverage")
        evaluate(cases, probes_only=args.stage == "probes")


if __name__ == "__main__":
    main()
