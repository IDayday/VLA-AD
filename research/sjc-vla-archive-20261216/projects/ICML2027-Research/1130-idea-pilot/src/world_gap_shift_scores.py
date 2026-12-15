"""Export blind tracked action features before computing independent crossed labels."""

import argparse
from collections import Counter
from functools import lru_cache
from pathlib import Path
from time import sleep

import numpy as np

from motion_action_range import decelerate
from motion_anchored_menu import retime as retime_rl
from native_il_action_menu import ACTIONS as IL_NAMES, SLOPES, localize, retime as retime_il, three_action_outcomes
from qwen_cohort import PILOT, digest, read, write_local
from world_action_menu import ego_at, longitudinal_menu
from world_gap_shift_inputs import MANIFEST, ROOT
from world_late_ramp_inputs import publish_frozen
from world_motion_design import moving_boxes
from world_motion_inputs import WORLDS
from world_pair_physics import DT, controls_for_native, library, rollout_ego
from world_view_inputs import require


OUT = PILOT / "results/world-gap-shift"
FEATURES = OUT / "blind-features.json"
FEATURE_LOCK = OUT / "blind-features-lock.json"
RENDERED = ROOT / "rendered"
N_STEPS = 16
SPEED_FRACTIONS = tuple(n for n in range(0, 101, 5) if n not in (25, 45, 75))
FIXED_NAMES = ("proceed", "yield45")
DENSE_NAMES = (*FIXED_NAMES, "yield75", "yield25", "stop4", *(f"speed{n}" for n in SPEED_FRACTIONS))
RL_NAMES = ("native_rl", "retimed_alpha_040")
ALL_NAMES = (*DENSE_NAMES, *IL_NAMES, *RL_NAMES)
MENUS = {"fixed2": FIXED_NAMES, "dense23": DENSE_NAMES, "il3": IL_NAMES, "rl2": RL_NAMES}
TIMES = np.arange(N_STEPS + 1) * DT


@lru_cache(maxsize=1)
def feature_code():
    modules = (Path(__file__).name, "native_il_action_menu.py", "motion_anchored_menu.py", "motion_action_range.py",
               "world_action_menu.py", "world_pair_physics.py")
    return {name: digest(Path(__file__).with_name(name)) for name in modules}


def deployment_case(template):
    fields = ("id", "pair_id", "decision_step", "exposure_steps", "ego_states_prefix")
    return {field: template[field] for field in fields}


def ego_state(case):
    prefix, step = case["ego_states_prefix"], case["decision_step"]
    require(step == len(prefix) - 1 and step >= 6, "The original clear ego prefix is inconsistent")
    state = ego_at(None, prefix, step)
    require(state is not None and np.isfinite(state).all(), "The deployment state is not the frozen moving ego state")
    return state


def current_menu(case, static, render):
    require(case["id"] == static["case_id"] == render["case_id"]
            and case["pair_id"] == static["pair_id"] == render["pair_id"], "The scene and repeated-current query differ")
    focus = case["decision_step"] * 250_000
    require(static["frames_sha256"] == render["frames_sha256"] and static["shared_ego_and_navigation"]
            and static["actual_rgb_content_timestamps_us"] == [focus] * 4 and render["current_rgb_exact"],
            "Input is not the common native static branch")
    rows = {r["head"]: r for r in static["actions"]}
    require(set(rows) == {"rl", "il"} and len(static["actions"]) == 2
            and len({r["seed"] for r in rows.values()}) == len({r["expert_noise_sha256"] for r in rows.values()}) == 1
            and all(r["world"] == "repeated-current" for r in rows.values()), "Original IL and RL action noise is unmatched")
    il, rl = (np.asarray(rows[head]["native_trajectory"], dtype=np.float32) for head in ("il", "rl"))
    require(il.shape == rl.shape == (50, 3) and all(np.isfinite(p).all() for p in (il, rl)),
            "Expected official 50x3 native trajectories")
    return [*(retime_il(il, alpha) for alpha in SLOPES), rl, retime_rl(rl, .40)]


def deployment_tracks(case, static, render):
    ego = ego_state(case)
    dense = [*longitudinal_menu(ego, N_STEPS), decelerate(ego, .75, 2), decelerate(ego, .25, 2), decelerate(ego, 0, 4),
             *(decelerate(ego, n / 100, 2) for n in SPEED_FRACTIONS)]
    native = [controls_for_native(plan, ego, horizon_s=4.) for plan in current_menu(case, static, render)]
    tracks = np.stack([localize(rollout_ego(ego, controls), ego) for controls in [*dense, *native]])
    require(tracks.shape == (28, 17, 3) and np.isfinite(tracks).all() and np.count_nonzero(tracks[:, 0]) == 0,
            "Unexpected candidate scope or invalid decision origin")
    distances = np.linalg.norm(np.diff(tracks[:, :, :2], axis=1), axis=2).sum(axis=1)
    require(distances[0] > 0 and np.isclose(distances[0], distances[:len(DENSE_NAMES)].max(), atol=1e-10),
            "Reference proceed is not the longest dense action")
    return [{"id": case["id"], "name": name, "local_xy_yaw_17": path.tolist(), "nominal_metres": float(distance)}
            for name, path, distance in zip(ALL_NAMES, tracks, distances, strict=True)]


def feature_case(case):
    folder = RENDERED / case["id"]
    source = folder / "REPEATED_CURRENT.json"
    rejected = folder / "RENDER_FAILED.json"
    render_path = folder / "RENDER.json"
    if rejected.is_file():
        return None, "native_prefix_excluded"
    if render_path.is_file() and not read(render_path)["current_rgb_exact"]:
        return None, "native_optical_excluded"
    if not source.is_file():
        return None, "pending"
    cache = OUT / "feature-parts" / f"{case['id']}.json"
    identity = {"repeated_current_sha256": digest(source), "render_receipt_sha256": digest(render_path),
                "code_sha256": feature_code()}
    if cache.exists():
        cached = read(cache)
        require(cached["source"] == identity, "Deployment feature provenance changed")
        return cached, "complete"
    render = read(render_path)
    require(render["manifest_sha256"] == digest(MANIFEST) and render["frames_sha256"] == digest(folder / "frames.zip"),
            "Native image provenance changed")
    static = read(source)
    require(static["paired_actions_sha256"] == digest(folder / "ACTIONS.json"), "Static plans do not bind to paired run")
    rows = deployment_tracks(case, static, render)
    cached = {"source": identity, "candidates": rows}
    publish_frozen(cache, cached)
    print(f"{case['id']}: blind features ready", flush=True)
    return cached, "complete"


def generate_features(templates, follow):
    cases = [deployment_case(c) for c in templates]
    while True:
        rows = [feature_case(case) for case in cases]
        counts = Counter(status for _, status in rows)
        if not counts["pending"]:
            break
        if not follow:
            print(dict(counts), flush=True)
            return
        sleep(10)
    available = {case["id"]: result for case, (result, _) in zip(cases, rows, strict=True) if result is not None}
    orders = {name: list(actions) for name, actions in MENUS.items()}
    publish_frozen(FEATURES, {"schema": "world_gap_shift_blind_paths_v1", "menu_order": orders,
                              "rows": [row for group in available.values() for row in group["candidates"]]})
    publish_frozen(FEATURE_LOCK, {"schema": 1, "manifest_sha256": digest(MANIFEST), "features_sha256": digest(FEATURES),
                                  "frozen_count": len(cases), "counts": dict(counts),
                                  "states": [{"id": case["id"], "status": status} for case, (_, status)
                                             in zip(cases, rows, strict=True)],
                                  "candidate_source": {case_id: result["source"] for case_id, result in available.items()}})
    print(f"Published blind-features: {dict(counts)}", flush=True)


def score_case(case, observed, pairs, names=ALL_NAMES):
    state = ego_state(case)
    local = np.asarray([r["local_xy_yaw_17"] for r in observed])
    nominal = np.asarray([r["nominal_metres"] for r in observed])
    require(local.shape == (len(names), 17, 3) and np.isfinite(local).all() and np.count_nonzero(local[:, 0]) == 0,
            "Unqualified local path export")
    require([r["name"] for r in observed] == list(names), "Action feature order changed")
    c, s = np.cos(state[2]), np.sin(state[2])
    rotation = np.array([[c, -s], [s, c]])
    anchor = case["actor_anchor"]
    actual_anchor = np.asarray(anchor["xy_m"])
    projected = (actual_anchor - state[:2]) @ rotation
    require(np.allclose(projected, [case["gap_m"], 0], atol=1e-10) and abs(np.sin(anchor["yaw_rad"] - state[2])) < 1e-12
            and np.cos(anchor["yaw_rad"] - state[2]) > 0,
            "The frozen actor is not aligned with the original clear state")
    dims = pairs[case["pair_id"]]["added_actor"]["wlh_m"]
    native_boxes = [moving_boxes(actual_anchor, anchor["yaw_rad"], dims, case["speed_m_s"][w], TIMES) for w in WORLDS]
    local_boxes = [moving_boxes(projected, 0, dims, case["speed_m_s"][w], TIMES) for w in WORLDS]
    to_world = np.concatenate((local[..., :2] @ rotation.T + state[:2], (local[..., 2] + state[2])[..., None]), axis=-1)
    distance, contact, first, clearance, score = three_action_outcomes(local, local_boxes, nominal[0])
    distance2, contact2, first2, clearance2, score2 = three_action_outcomes(to_world, native_boxes, nominal[0])
    require(np.allclose(distance, nominal, atol=1e-10) and np.allclose(distance, distance2, atol=1e-10)
            and np.array_equal(contact, contact2) and np.array_equal(first, first2)
            and np.allclose(clearance, clearance2, atol=1e-10) and np.allclose(score, score2, atol=1e-9),
            "The independent world-coordinate SAT and published local-frame replay disagree")
    return {"id": case["id"], "group": case["group"], "fold": case["fold"], "reference_proceed_metres": float(nominal[0]),
            "actor_speed_m_s": [case["speed_m_s"][w] for w in WORLDS], "actor_headway_m": case["gap_m"],
            "actor_box_wlh_m": dims,
            "foreground_contact": contact.tolist(), "first_contact_step": first.tolist(),
            "minimum_separation_m": clearance.tolist(), "score_pp_of_nominal_proceed": score.tolist()}


def generate_labels(templates, probes_only):
    lock = read(FEATURE_LOCK)
    require(lock["features_sha256"] == digest(FEATURES) and lock["manifest_sha256"] == digest(MANIFEST),
            "Outcomes require the original immutable blind candidate export")
    rows = read(FEATURES)["rows"]
    grouped = {}
    for feature in rows:
        grouped.setdefault(feature["id"], []).append(feature)
    require(set(grouped) == {row["id"] for row in lock["states"] if row["status"] == "complete"},
            "Outcome evaluation coverage changed")
    _, pairs = library()
    if probes_only:
        probes = []
        for case in templates:
            if case["id"] not in grouped:
                continue
            items = grouped[case["id"]][:len(FIXED_NAMES)]
            result = score_case(case, items, pairs, FIXED_NAMES)
            probes.append({"id": case["id"], "group": case["group"], "fold": case["fold"],
                           "dataset": case["group"].split("/", maxsplit=1)[0], "speed_m_s": case["speed_m_s"],
                           "contact": result["foreground_contact"]})
        publish_frozen(OUT / "probe-only.json", {"schema": "world_gap_shift_fixed_feedback_v1",
                       "features_sha256": lock["features_sha256"], "manifest_sha256": lock["manifest_sha256"],
                       "world_order": list(WORLDS), "action_order": list(FIXED_NAMES), "rows": probes})
        print(f"Published 2x2 fixed probing feedback for {len(probes)} cases", flush=True)
        return
    labels = [score_case(case, grouped[case["id"]], pairs) for case in templates if case["id"] in grouped]
    publish_frozen(OUT / "private-labels.json", {"schema": "world_gap_shift_crossed_foreground_v1",
                   "features_sha256": lock["features_sha256"], "manifest_sha256": lock["manifest_sha256"],
                   "world_order": list(WORLDS), "action_order": list(ALL_NAMES), "time_s": TIMES.tolist(),
                   "step_no_contact": -1, "scopes": "Single exogenous lead-car SAT events, no background or closed-loop score.",
                   "world_vs_local_sat_agreement": "All cases and actions, contacts and first contact steps exact",
                   "rows": labels})
    print(f"Published crossed labels for {len(labels)} private cases", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("features", "probes", "labels"))
    ap.add_argument("--follow", action="store_true")
    args = ap.parse_args()
    templates = read(MANIFEST)["cases"]
    if args.stage == "features":
        generate_features(templates, args.follow)
    else:
        require(not args.follow, "Evaluate only the frozen complete candidate roster")
        generate_labels(templates, probes_only=args.stage == "probes")


if __name__ == "__main__":
    main()
