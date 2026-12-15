"""Validate foreground/background decomposition with native HUGSIM steps on a frozen sample."""

import argparse
from collections import Counter
import fcntl
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
from time import monotonic

import numpy as np

from feedback_data import save_arrays
from native_il_action_menu import ACTIONS as IL_NAMES, localize
from qwen_cohort import PILOT, digest, read, write_local
from world_action_menu import longitudinal_menu
from world_gap_shift_inputs import ROOT, MANIFEST, load_cases
from world_gap_shift_scores import FIXED_NAMES, RL_NAMES, ego_state
from world_motion_env_run import ATOL as ACTOR_ATOL, focal_actor, frame_identity, native_contacts
from world_motion_inputs import WORLDS
from world_motion_physics_check import actor_boxes, evaluate_tracks
from world_pair_physics import DT, rollout_ego, wheelbase
from world_view_render import check_input, configure, restore_ego, start_environment


OUT = PILOT / "results/world-gap-native-validation"
FEATURE_PARTS = PILOT / "results/world-gap-shift/feature-parts"
BINDING = OUT / "sample.json"
SALT = "gap-shift-native-background-a-or-b-v1"
DATASETS = ("kitti360", "nuscenes", "pandaset", "waymo")
ACTIONS = (*FIXED_NAMES, *IL_NAMES, *RL_NAMES)
ENVIRONMENTS = ("clear", *WORLDS)
HORIZON_STEPS = 16
TIMES = np.arange(HORIZON_STEPS + 1) * DT
PATH_ATOL = 1e-8
CERTIFICATE_DIR = PILOT / "results/motion-label-transport/blind54"
CERTIFICATE_ACTIONS = ("proceed", "yield45", "il_native", "il_alpha_065", "il_alpha_025",
                       "rl_native", "rl_alpha_040")
CERTIFICATE_CODES = {-1: "pass", 0: "abstain", 1: "contact"}


def stable(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def sample_hash(case):
    fields = ("id", "group", "pair_id", "decision_step", "exposure_steps")
    return sha256(SALT.encode() + b"|" + stable({key: case[key] for key in fields})).hexdigest()


def freeze():
    source = read(MANIFEST)
    entries = source["cases"]
    if len(entries) != 54 or len({r["id"] for r in entries}) != 54:
        raise ValueError("Expected the frozen blind 54-input board")
    selected = []
    for dataset in DATASETS:
        scoped = sorted((r for r in entries if r["group"].split("/", 1)[0] == dataset), key=sample_hash)
        used = set()
        for case in scoped:
            if case["group"] in used:
                continue
            selected.append({"id": case["id"], "dataset": dataset, "group": case["group"],
                             "pair_id": case["pair_id"], "selection_sha256": sample_hash(case)})
            used.add(case["group"])
            if len(used) == 2:
                break
        if len(used) != 2:
            raise ValueError(f"Only one eligible reconstruction in {dataset}")
    payload = {"status": "frozen_input_sample", "selection_salt": SALT, "manifest": str(MANIFEST),
               "manifest_sha256": digest(MANIFEST), "samples": selected, "actions": list(ACTIONS),
               "worlds": list(ENVIRONMENTS), "clock_s": DT, "steps_per_arm": HORIZON_STEPS,
               "expected_arms": len(selected) * len(ACTIONS) * len(ENVIRONMENTS),
               "selection_fields": ["id", "group", "pair_id", "decision_step", "exposure_steps"]}
    if BINDING.is_file():
        if read(BINDING) != payload:
            raise ValueError("Frozen environmental sample changed")
    else:
        write_local(BINDING, payload)
    return payload


def roster(requested=None):
    fixed = freeze()
    expected = {s["id"]: s for s in fixed["samples"]}
    original = {c["id"]: c for c in read(MANIFEST)["cases"]}
    if requested and not set(requested) <= set(expected):
        raise ValueError("Choose only cases in the fixed native validation sample")
    ids = [s["id"] for s in fixed["samples"] if not requested or s["id"] in requested]
    normalized = {c["id"]: c for c in load_cases(ids)}
    for token in ids:
        if sample_hash(original[token]) != expected[token]["selection_sha256"]:
            raise ValueError("Sample input changed")
    return [(original[token], normalized[token]) for token in ids]


def recover_controls(local_path, ego):
    """Recover a numerical input from the frozen rollout without rerunning iLQR."""
    points = np.asarray(local_path, dtype=np.float64)
    headings = np.unwrap(points[:, 2])
    delta = np.diff(points[:, :2], axis=0)
    axes = np.column_stack((np.cos(headings[:-1]), np.sin(headings[:-1])))
    velocity = (axes * delta).sum(axis=1) / DT
    turn = np.diff(headings)
    speed_observed = np.abs(velocity) >= 1e-9
    if np.any((~speed_observed) & (np.abs(turn) > 1e-9)):
        raise ValueError("Frozen trajectory has yaw change with zero displacement")
    steer = np.full(len(points), np.nan)
    steer[0] = ego[4]
    steer[1:][speed_observed] = np.arctan(
        -turn[speed_observed] * wheelbase() / (DT * velocity[speed_observed]))
    known = np.flatnonzero(np.isfinite(steer))
    steer = np.interp(np.arange(len(steer)), known, steer[known])
    velocity = np.r_[ego[3], velocity]
    controls = np.column_stack((np.diff(velocity) / DT, np.diff(steer) / DT))
    return controls, int(np.count_nonzero(~speed_observed))


def from_feature_part(template, case):
    case_id = case["id"]
    file = FEATURE_PARTS / f"{case_id}.json"
    row = read(file)
    render = ROOT / "rendered" / case_id / "RENDER.json"
    static_plan = render.with_name("REPEATED_CURRENT.json")
    if (row["source"]["render_receipt_sha256"] != digest(render)
            or row["source"]["repeated_current_sha256"] != digest(static_plan)):
        raise ValueError(f"Altered score-free feature provenance for {case_id}")
    by_action = {a["name"]: a for a in row["candidates"]}
    if not set(ACTIONS) <= by_action.keys() or any(by_action[name]["id"] != case_id for name in ACTIONS):
        raise ValueError(f"Expected the seven fixed actions for {case_id}")
    local = np.asarray([by_action[n]["local_xy_yaw_17"] for n in ACTIONS])
    metres = np.asarray([by_action[n]["nominal_metres"] for n in ACTIONS])
    ego = ego_state(template)
    if (local.shape != (7, 17, 3) or metres.shape != (7,) or not np.isfinite(local).all()
            or not np.isfinite(metres).all() or np.any(local[:, 0] != 0)):
        raise ValueError("Invalid archived local trajectory")
    controls = list(longitudinal_menu(ego, HORIZON_STEPS))
    nonidentifiable = [0, 0]
    for plan in local[2:]:
        u, unknown = recover_controls(plan, ego)
        controls.append(u)
        nonidentifiable.append(unknown)
    states = np.asarray([rollout_ego(ego, u) for u in controls])
    rel = np.asarray([localize(x, ego) for x in states])
    path_error = np.max(np.abs(local - rel), axis=(1, 2))
    distance_error = np.abs(metres - np.linalg.norm(np.diff(states[:, :, :2], axis=1), axis=-1).sum(axis=1))
    if not np.isfinite(controls).all() or max(path_error) > PATH_ATOL or max(distance_error) > PATH_ATOL:
        raise ValueError(f"Frozen local17 cannot be replayed from recovered controls: {case_id}")
    bind = OUT / "inputs" / f"{case_id}.npz"
    if not bind.is_file():
        save_arrays(bind, ego=ego, controls=np.asarray(controls), local_xy_yaw=local, nominal_metres=metres,
                    action=np.asarray(ACTIONS), time_s=TIMES)
    else:
        with np.load(bind, allow_pickle=False) as old:
            data = (("ego", ego), ("controls", np.asarray(controls)), ("local_xy_yaw", local),
                    ("nominal_metres", metres))
            if not all(np.array_equal(old[key], value) for key, value in data):
                raise ValueError("Frozen native command cache changed")
    report = {"id": case_id, "input_feature_part": str(file), "input_feature_sha256": digest(file),
              "repeated_current_sha256": digest(static_plan), "render_sha256": digest(render),
              "numeric_command_cache": str(bind), "numeric_command_sha256": digest(bind),
              "control_source": ["original_fixed_formula"] * 2 + ["inverse_frozen_local17"] * 5,
              "unidentified_steer_samples": nonidentifiable, "max_path_delta_by_action": path_error.tolist(),
              "max_distance_delta_m_by_action": distance_error.tolist()}
    write_local(bind.with_suffix(".json"), report)
    return report


def preflight(requested=None):
    cases = roster(requested)
    receipt = [from_feature_part(template, case) for template, case in cases]
    certificate, _ = certificates()
    result = {"status": "cpu_controls_verified", "binding_sha256": digest(BINDING),
              "cpu_cases": len(receipt), "validated_controls": len(receipt) * len(ACTIONS),
              "max_path_abs_delta": max(x for row in receipt for x in row["max_path_delta_by_action"]),
              "number_of_unidentified_steer_samples": sum(sum(r["unidentified_steer_samples"]) for r in receipt),
              "three_state_certificate": certificate,
              "native_environment_steps_executed": False, "rows": receipt}
    if requested is None:
        write_local(OUT / "cpu-preflight.json", result)
    return result


def certificates():
    lock_file = CERTIFICATE_DIR / "blind-lock.json"
    prediction_file = CERTIFICATE_DIR / "blind-predictions.npz"
    fingerprint_file = CERTIFICATE_DIR / "blind-path-fingerprints.json"
    lock, fingerprints = read(lock_file), read(fingerprint_file)
    blind_features = PILOT / "results/world-gap-shift/blind-features.json"
    if (lock["status"] != "locked_without_target_labels" or lock["panel"] != "blind54"
            or lock["source_inputs_sha256"][str(blind_features)] != digest(blind_features)
            or lock["predictions_sha256"] != digest(prediction_file)
            or fingerprints["blind_lock_sha256"] != digest(lock_file)
            or fingerprints["worlds"] != list(WORLDS)):
        raise ValueError("Blind three-state predictions do not bind to the frozen candidate features")
    rows = {r["id"]: r["trajectory_sha256"] for r in fingerprints["rows"]}
    with np.load(prediction_file, allow_pickle=False) as data:
        ids, names, predictions = data["id"].tolist(), data["actions"].tolist(), data["prediction"]
    if (len(ids) != len(set(ids)) or len(names) != len(set(names)) or set(ids) != set(rows)
            or names != fingerprints["actions"] or predictions.shape != (54, 2, 28)
            or not np.isin(predictions, list(CERTIFICATE_CODES)).all()):
        raise ValueError("Blind three-state axes differ from the frozen design")
    indices = [names.index(name) for name in CERTIFICATE_ACTIONS]
    by_case = {}
    for s in read(BINDING)["samples"]:
        token = s["id"]
        part = read(FEATURE_PARTS / f"{token}.json")
        paths = {r["name"]: r["local_xy_yaw_17"] for r in part["candidates"]}
        by_case[token] = {name: {} for name in ACTIONS}
        for name, j in zip(ACTIONS, indices, strict=True):
            checksum = sha256(np.ascontiguousarray(paths[name], dtype="<f8")).hexdigest()
            if checksum != rows[token][j]:
                raise ValueError(f"Blind three-state action fingerprint differs at {token}/{name}")
            for w, world in enumerate(WORLDS):
                by_case[token][name][world] = CERTIFICATE_CODES[int(predictions[ids.index(token), w, j])]
    return {"blind_lock_sha256": digest(lock_file), "blind_prediction_sha256": digest(prediction_file),
            "candidate_fingerprints_sha256": digest(fingerprint_file), "field": "prediction",
            "action_mapping": dict(zip(ACTIONS, CERTIFICATE_ACTIONS, strict=True))}, by_case


def camera_shapes(obs):
    return {name: list(image.shape) for name, image in obs["rgb"].items()}


def arm(env, case, world, action, numeric, native, clear):
    """Advance the real environment only; retain native state, route and contact event times."""
    state = case["ego_states_prefix"][-1]
    env.planner = clear if world == "clear" else native
    restore_ego(env, state, case["steering"])
    if world == "clear":
        env.render_kwargs["planning"] = [{}, {}]
    else:
        focal_actor(env, case, world)
    focal = check_input(env, state)
    started = monotonic()
    obs = env._get_obs()
    initial = {"time_s": float(focal["timestamp"]), "ego_box": focal["ego_box"],
               "ego_world_state": [*focal["ego_box"][:2], focal["ego_box"][6],
                                   focal["ego_velo"], focal["ego_steer"]],
               "actor_boxes": focal["obj_boxes"], "rgb": frame_identity(obs), "nav_command": focal["command"]}
    rows = []
    with native_contacts() as contact:
        for i, pair in enumerate(numeric, 1):
            contact.clear()
            tick_start = monotonic()
            obs, reward, terminated, truncated, info = env.step({"acc": float(pair[0]), "steer_rate": float(pair[1])})
            elapsed = monotonic() - tick_start
            if set(contact) != {"foreground", "background"} or info["collision"] != any(contact.values()):
                raise ValueError("Native combined and decomposed collision flags differed")
            if info["timestamp"] != initial["time_s"] + i * DT or len(info["obj_boxes"]) != int(world != "clear"):
                raise ValueError("Native step shifted clock or number of actors")
            completion, offset = map(float, env.route_completion)
            rows.append({
                "step": i, "timestamp": float(info["timestamp"]), "elapsed_s": elapsed,
                "control_acc_m_s2_steer_rate_rad_s": pair.tolist(),
                "ego_box": info["ego_box"], "world_ego_state": [*info["ego_box"][:2], info["ego_box"][6],
                                                               info["ego_velo"], info["ego_steer"]],
                "actor_boxes": info["obj_boxes"], "front": contact["foreground"], "background": contact["background"],
                "route_offset_m": offset, "route_completion": completion, "offroute": offset > 10,
                "route_success": completion >= 1, "reward": float(reward), "terminated": bool(terminated),
                "truncated": bool(truncated), "render_shapes": camera_shapes(obs),
            })
            if terminated or truncated:
                break
    positions = np.asarray([initial["ego_box"][:2], *[r["ego_box"][:2] for r in rows]])
    return {"world": world, "action": action, "initial": initial, "steps": rows,
            "native_length_m": float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum()),
            "final_terminating_reward": rows[-1]["reward"] if rows[-1]["terminated"] else None,
            "observed_end_step": rows[-1]["step"], "native_environment_class": type(env).__name__,
            "elapsed_s": monotonic() - started, "requested_steps": len(numeric),
            "native_step_source": str(Path(inspect.getsourcefile(type(env).step)).resolve())}


def when(rows, key):
    return next((r["step"] for r in rows if r[key]), None)


def first_known(*steps):
    values = [step for step in steps if step is not None]
    return min(values) if values else None


def physical_trace_check(trace, expected):
    rows = trace["steps"]
    actual = np.asarray([trace["initial"]["ego_world_state"], *[r["world_ego_state"] for r in rows]])
    displacement = np.linalg.norm(np.diff(expected[:len(actual), :2], axis=0), axis=1).sum()
    stop_logic = all(
        r["terminated"] == any(r[k] for k in ("front", "background", "offroute", "route_success"))
        and not r["truncated"]
        and r["reward"] == (1000 if r["route_success"] else -50 if r["offroute"] else -100
                            if r["front"] or r["background"] else 0)
        for r in rows
    )
    complete = rows[-1]["terminated"] or len(rows) == HORIZON_STEPS
    return {"native_ego_max_abs_delta": float(np.max(np.abs(actual - expected[:len(actual)]))),
            "native_distance_delta_m": float(abs(trace["native_length_m"] - displacement)),
            "native_stop_reward_logic_exact": stop_logic and complete}


def audit_action(native_worlds, expected, actor):
    shared = native_worlds["clear"]["steps"]
    shared_background, shared_route = when(shared, "background"), when(shared, "offroute")
    b = first_known(shared_background, shared_route)
    benign_success = when(shared, "route_success") if b is None else None
    certs = {"clear_b_step": b, "clear_background_step": shared_background, "clear_offroute_step": shared_route,
             "clear_route_success_step": when(shared, "route_success"), "clear_observed_front_step": when(shared, "front"),
             "clear_physical_parity": physical_trace_check(native_worlds["clear"], expected), "worlds": {}}
    contacts, clearance = evaluate_tracks(expected, actor)
    if contacts[:, 0].any():
        raise ValueError("A frozen focal state already contacted the foreground actor")
    for im, world in enumerate(WORLDS):
        treated = native_worlds[world]["steps"]
        an = np.flatnonzero(contacts[im])
        a = int(an[0]) if len(an) else None
        a_window = a if a is None or benign_success is None or a <= benign_success else None
        observed_first = when(treated, "front")
        failure = first_known(observed_first, when(treated, "background"), when(treated, "offroute"))
        earliest = first_known(a_window, b)
        common = min(len(treated), len(shared))
        common_bg_route_equal = all(all(s[k] == t[k] for k in (
            "background", "offroute", "route_completion", "route_offset_m"))
            for s, t in zip(shared[:common], treated[:common], strict=True))
        common_state_equal = all(s["world_ego_state"] == t["world_ego_state"]
                                 for s, t in zip(shared[:common], treated[:common], strict=True))
        observed_contact_correct = observed_first == (a if a is not None and a <= len(treated) else None)
        native = np.asarray([native_worlds[world]["initial"]["actor_boxes"][0],
                             *[r["actor_boxes"][0] for r in treated]])
        actor_delta = native - actor[im, :len(native)]
        actor_delta[:, 6] = np.arctan2(np.sin(actor_delta[:, 6]), np.cos(actor_delta[:, 6]))
        certs["worlds"][world] = {
            "a_full_window_step": a, "a_effective_window_step": a_window, "native_front_step": observed_first,
            "native_failure_step": failure, "native_background_step": when(treated, "background"),
            "native_offroute_step": when(treated, "offroute"), "native_success_step": when(treated, "route_success"),
            "expected_failure_step_a_or_b": earliest, "a_or_b_exact": failure == earliest,
            "a_censored_by_earlier_native_termination": a is not None and observed_first is None and a > len(treated),
            "a_full_window_clear": a is None, "a_full_window_clear_but_native_failed": a is None and failure is not None,
            "a_full_window_minimum_separating_margin_m": float(clearance[im].min()),
            "shared_b_flags_and_route_exact_on_observed_steps": common_bg_route_equal,
            "shared_ego_exact_on_observed_steps": common_state_equal, "shared_steps": common,
            "native_actor_xy_max_delta_m": float(np.max(np.abs(actor_delta[:, :2]))),
            "native_actor_yaw_max_delta_rad": float(np.max(np.abs(actor_delta[:, 6]))),
            "native_actor_dims_exact": bool(np.count_nonzero(actor_delta[:, 3:6]) == 0),
            "native_front_matches_in_observed_prefix": observed_contact_correct,
            **physical_trace_check(native_worlds[world], expected),
        }
    return certs


def run_case(core, template, case, binding):
    from sim.utils.plan import planner

    receipt_path = OUT / "inputs" / f"{case['id']}.json"
    control_receipt = read(receipt_path)
    cache = Path(control_receipt["numeric_command_cache"])
    if digest(cache) != control_receipt["numeric_command_sha256"]:
        raise ValueError("Verified commands changed")
    with np.load(cache, allow_pickle=False) as data:
        control, ego = data["controls"], data["ego"]
    scratch = OUT / "native-scenes" / case["id"]
    wrapper, setup, model = start_environment(core, case, scratch)
    env = wrapper.unwrapped
    try:
        native_points = env.points
        native_checkpoint_sha = sha256(np.ascontiguousarray(native_points.detach().cpu().numpy())).hexdigest()
        shared_planner = planner([], ground=env.ground_model, dt=DT)
        traffic = env.planner
        outputs = {}
        dims = case["actor_boxes_prefix"]["slow"][-1][3:6]
        actor = actor_boxes(template, dims, TIMES)
        for name, rows in zip(ACTIONS, control, strict=True):
            expected = rollout_ego(ego, rows)
            arms = {world: arm(env, case, world, name, rows, traffic, shared_planner) for world in ENVIRONMENTS}
            shared_init = arms["clear"]["initial"]
            public_state = ("ego_world_state", "ego_box", "time_s", "nav_command")
            initial_same = (all(all(arms[w]["initial"][k] == shared_init[k] for k in public_state) for w in WORLDS)
                            and np.allclose(shared_init["ego_world_state"], ego, rtol=0, atol=1e-10))
            if (not initial_same or arms["slow"]["initial"]["rgb"] != arms["fast"]["initial"]["rgb"]
                    or arms["slow"]["initial"]["actor_boxes"] != arms["fast"]["initial"]["actor_boxes"]
                    or shared_init["actor_boxes"]):
                raise ValueError("Native focal camera/state/actor intervention changed")
            outputs[name] = {"arms": arms, "nominal_metres": float(np.linalg.norm(np.diff(expected[:, :2], axis=0), axis=1).sum()),
                             "audit": audit_action(arms, expected, actor)}
            print(case["id"], name, "native arms 3", "steps", sum(len(a["steps"]) for a in arms.values()), flush=True)
        return {"case_id": case["id"], "group": template["group"], "status": "recorded_native_env",
                "binding_sha256": digest(binding), "cpu_command_sha256": digest(receipt_path),
                "source_sha256": digest(Path(__file__)), "setup_s": setup,
                "common_static_checkpoint": str(model / "scene.pth"),
                "common_bg_points_sha256": native_checkpoint_sha, "common_bg_points_count": int(len(native_points)),
                "common_bg_points_unchanged": (env.points is native_points and native_checkpoint_sha ==
                                                sha256(np.ascontiguousarray(env.points.detach().cpu().numpy())).hexdigest()),
                "common_ground_ply_sha256": digest(scratch / "ground.ply"),
                "common_scene_ply_sha256": digest(scratch / "scene.ply"), "results": outputs}
    finally:
        wrapper.close()


def assemble():
    fixed = freeze()
    certificate_source, certificate_by_case = certificates()
    records, refs, missing = [], {}, []
    for item in fixed["samples"]:
        token = item["id"]
        path = OUT / "cases" / f"{token}.json"
        if not path.is_file():
            missing.append(token)
            continue
        receipt = read(path)
        if (receipt["case_id"] != token or receipt["binding_sha256"] != digest(BINDING)
                or receipt["source_sha256"] != digest(Path(__file__)) or set(receipt["results"]) != set(ACTIONS)):
            raise ValueError(f"Native physical receipt changed at {token}")
        refs[token] = {"path": str(path), "sha256": digest(path)}
        records.append(receipt)
    series = [data for row in records for data in row["results"].values()]
    all_arms = [a for row in series for a in row["arms"].values()]
    other_arms = [v for row in series for v in row["audit"]["worlds"].values()]
    clear_lap = [row["arms"]["clear"] for row in series]
    terms = Counter(kind for a in all_arms for kind in ("front", "background", "offroute", "route_success")
                    if when(a["steps"], kind) is not None)
    parity = [r["audit"]["clear_physical_parity"] for r in series] + other_arms
    max_ego_delta = max((r["native_ego_max_abs_delta"] for r in parity), default=0)
    max_path_delta = max((r["native_distance_delta_m"] for r in parity), default=0)
    max_actor_xy_delta = max((r["native_actor_xy_max_delta_m"] for r in other_arms), default=0)
    max_actor_yaw_delta = max((r["native_actor_yaw_max_delta_rad"] for r in other_arms), default=0)
    checks = {"a_or_b_mismatch": sum(not r["a_or_b_exact"] for r in other_arms),
              "common_b_mismatch": sum(not r["shared_b_flags_and_route_exact_on_observed_steps"] for r in other_arms),
              "shared_ego_mismatch": sum(not r["shared_ego_exact_on_observed_steps"] for r in other_arms),
              "observed_foreground_mismatch": sum(not r["native_front_matches_in_observed_prefix"] for r in other_arms),
              "native_termination_mismatch": sum(not r["native_stop_reward_logic_exact"] for r in parity),
              "native_ego_distance_parity_mismatch": sum(r["native_ego_max_abs_delta"] > PATH_ATOL
                                                          or r["native_distance_delta_m"] > PATH_ATOL for r in parity),
              "native_actor_pose_mismatch": sum(r["native_actor_xy_max_delta_m"] > ACTOR_ATOL
                                                 or r["native_actor_yaw_max_delta_rad"] > 1e-6
                                                 or not r["native_actor_dims_exact"] for r in other_arms),
              "clear_foreground_mismatch": sum(r["audit"]["clear_observed_front_step"] is not None for r in series),
              "background_asset_mismatch": sum(not r["common_bg_points_unchanged"] for r in records)}
    joined = []
    clear_for_local_pass, clear_for_frozen_pass = {}, {}
    for record in records:
        token = record["case_id"]
        for name, candidate in record["results"].items():
            audit, arms = candidate["audit"], candidate["arms"]
            for world, outcome in audit["worlds"].items():
                decision = certificate_by_case[token][name][world]
                failed = outcome["native_failure_step"] is not None
                if outcome["a_full_window_clear"]:
                    clear_for_local_pass[(token, name)] = arms["clear"]
                if decision == "pass":
                    clear_for_frozen_pass[(token, name)] = arms["clear"]
                joined.append({"id": token, "action": name, "world": world, "frozen_certificate": decision,
                               "a_full_window_clear": outcome["a_full_window_clear"], "full_failed_natively": failed,
                               "native_front_step": outcome["native_front_step"],
                               "native_background_step": outcome["native_background_step"],
                               "native_offroute_step": outcome["native_offroute_step"],
                               "clear_b_step": audit["clear_b_step"],
                               "native_observed_end_step": arms[world]["observed_end_step"],
                               "native_length_m": arms[world]["native_length_m"]})
    passed = [r for r in joined if r["frozen_certificate"] == "pass"]
    def cost(rows):
        return {"native_arms": len(rows), "native_steps": sum(len(a["steps"]) for a in rows),
                "arm_wall_s": sum(a["elapsed_s"] for a in rows)}

    result = {"status": "accepted" if not missing and not any(checks.values()) else "pending_or_mismatch",
              "expected_arms": fixed["expected_arms"], "native_arms": len(all_arms), "missing_cases": missing,
              "stops_by_raw_condition": dict(terms), "native_steps": sum(len(a["steps"]) for a in all_arms),
              "foreground_a_clear": sum(r["a_full_window_clear"] for r in other_arms),
              "foreground_a_clear_with_native_failure": sum(r["a_full_window_clear_but_native_failed"] for r in other_arms),
              "frozen_certificate_counts": dict(Counter(r["frozen_certificate"] for r in joined)),
              "frozen_certificate_pass_with_native_failure": sum(r["full_failed_natively"] for r in passed),
              "frozen_certificate_pass_with_native_foreground": sum(r["native_front_step"] is not None for r in passed),
              "frozen_certificate_pass_with_full_window_a_contact": sum(not r["a_full_window_clear"] for r in passed),
              "frozen_certificate_pass_with_shared_b": sum(r["clear_b_step"] is not None for r in passed),
              "foreground_outcomes_censored_by_native_stops": sum(r["a_censored_by_earlier_native_termination"] for r in other_arms),
              "native_succeeded_at_route_end": sum(when(a["steps"], "route_success") is not None for a in all_arms),
              "native_any_early_stop": sum(len(a["steps"]) < HORIZON_STEPS for a in all_arms),
              "background_check_cost_all_actions": cost(clear_lap),
              "background_check_cost_for_actions_with_at_least_one_a_clear": cost(list(clear_for_local_pass.values())),
              "background_check_cost_for_actions_with_at_least_one_frozen_pass": cost(list(clear_for_frozen_pass.values())),
              "cluster_environment_setup_wall_s": sum(r["setup_s"] for r in records),
              "max_native_ego_state_abs_delta": max_ego_delta, "max_native_length_abs_delta_m": max_path_delta,
              "max_native_actor_xy_abs_delta_m": max_actor_xy_delta, "max_native_actor_yaw_abs_delta_rad": max_actor_yaw_delta,
              "original_shared_background_check": checks, "three_state_certificate_source": certificate_source,
              "receipts": refs}
    write_local(OUT / "certificate-and-native-results.json", joined)
    write_local(OUT / "acceptance.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("freeze", "preflight", "run", "assemble"))
    p.add_argument("--cases", nargs="+")
    args = p.parse_args()
    if args.stage == "freeze":
        print(freeze())
        return
    if args.stage == "preflight":
        print(preflight(args.cases))
        return
    if args.stage == "assemble":
        print(assemble())
        return
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise ValueError("Wait for the explicit accelerator handoff before running native environment steps")
    paths = roster(args.cases)
    preflight(args.cases)
    import qwen_hugsim as core
    import torch

    configure(core, 0, "world-gap-native-validation")
    for template, case in paths:
        path = OUT / "cases" / f"{case['id']}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not path.is_file():
                write_local(path, run_case(core, template, case, BINDING))
        torch.cuda.empty_cache()
    assemble()


if __name__ == "__main__":
    main()
