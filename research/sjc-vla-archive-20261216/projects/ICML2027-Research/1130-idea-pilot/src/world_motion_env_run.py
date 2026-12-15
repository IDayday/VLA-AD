"""Run four native HUGSIM environment arms at frozen temporal-twin decision points."""

import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
from functools import lru_cache
import gc
from hashlib import sha256
import inspect
import os
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from qwen_cohort import PILOT, digest, read, write_local
from world_motion_env_inputs import ACTIONS, BINDING, OUTPUT, actor_stats, selected_cases
from world_motion_inputs import WORLDS
from world_motion_physics_check import DT, actor_boxes, evaluate_tracks
from world_motion_physics_check import initial_ego, integrate, road, source_controls, static_checkpoint
from world_motion_render import native_actor
from world_view_render import check_input, configure, detect_collision, restore_ego, start_environment
from world_view_render import rigid_camera

PUBLIC_STATE = ("timestamp", "ego_box", "ego_velo", "ego_steer", "accelerate", "command")
ATOL = 2e-4


def load_inputs(requested, rank, shards):
    if not 0 <= rank < shards:
        raise ValueError("Invalid native environment case shard")
    return selected_cases(request=set(requested) if requested else None)[rank::shards]


def frame_identity(obs):
    return {name: {"sha256": sha256(np.ascontiguousarray(image)).hexdigest(),
                   "shape": list(image.shape), "dtype": str(image.dtype)}
            for name, image in obs["rgb"].items()}


def focal_actor(env, case, world):
    import torch

    actor_id, = env.planner.stats
    if type(env.planner.controller[actor_id]).__name__ != "ConstantPlanner":
        raise ValueError("Native environment must advance an exogenous ConstantPlanner")
    env.planner.stats[actor_id] = torch.as_tensor(actor_stats(case, world).copy(), dtype=torch.float32)
    box = case["actor_boxes_prefix"][world][-1]
    pose, projected = native_actor(env, actor_id, box, case["actor_asset_mount_height"])
    return actor_id, env.planner.stats[actor_id].detach().cpu().tolist(), pose.tolist(), projected


def observe_prefix(env, case):
    actor_id, = env.planner.stats
    evidence = []
    for i, state in enumerate(case["ego_states_prefix"]):
        steer = case["steering"] if i == case["decision_step"] else 0.0
        restore_ego(env, state, steer)
        for world in WORLDS:
            _, box = native_actor(env, actor_id, case["actor_boxes_prefix"][world][i],
                                  case["actor_asset_mount_height"])
            check_input(env, state)
            foreground, background = detect_collision(env)
            progress, offset = map(float, env.route_completion)
            evidence.append({"world": world, "step": i, "time_s": state["timestamp"], "actor_box": box,
                             "foreground_contact": foreground, "background_contact": background,
                             "route_offset_m": offset, "route_completion": progress})
    return evidence


@contextmanager
def native_contacts():
    """Record each collision detector's actual return value without changing its computation."""
    from hugsim_env.envs import hug_sim

    found = {}
    probe = {}
    for kind, name in (("foreground", "fg_collision_det"), ("background", "bg_collision_det")):
        original = getattr(hug_sim, name)

        def tap(*args, _original=original, _kind=kind, **kwargs):
            result = _original(*args, **kwargs)
            if _kind in found:
                raise ValueError(f"HUGSimEnv.step evaluated {_kind} twice")
            found[_kind] = bool(result)
            return result

        probe[name] = tap
    with patch.multiple(hug_sim, **probe):
        yield found


def run_arm(env, case, world, control_policy, steps, cadence_steps=1):
    """Inject one focal state, then run the original env at 4 Hz.

    control_policy(step, rgb, public_ego) returns (acceleration, steering_rate).
    Set cadence_steps to 1 or 2 for an update every 0.25 or 0.5 s.
    """
    if cadence_steps not in (1, 2):
        raise ValueError("The proposed replanning hook accepts 0.25 s or 0.5 s cadence")
    start = case["ego_states_prefix"][-1]
    restore_ego(env, start, case["steering"])
    aid, npc_stats, matrix, initial_box = focal_actor(env, case, world)
    info = check_input(env, start)
    obs = env._get_obs()
    initial = {"time_s": float(info["timestamp"]), "ego_box": info["ego_box"],
               "ego_state": [*info["ego_box"][:2], info["ego_box"][6], info["ego_velo"], info["ego_steer"]],
               "cameras": rigid_camera(env), "rgb": frame_identity(obs), "actor_id": aid,
               "actor_initial_stats_ab_height_yaw_speed": npc_stats,
               "actor_focal_b2w": matrix, "actor_box": initial_box}
    rows = []
    with native_contacts() as contact:
        for i in range(steps):
            if i % cadence_steps == 0:
                public = {key: info[key] for key in PUBLIC_STATE}
                command = np.asarray(control_policy(i, obs["rgb"], public), dtype=np.float64)
                if command.shape != (2,) or not np.isfinite(command).all():
                    raise ValueError("Control policy must return a finite acceleration and steering rate")
            contact.clear()
            started = monotonic()
            obs, reward, terminated, truncated, info = env.step({
                "acc": float(command[0]), "steer_rate": float(command[1]),
            })
            elapsed = monotonic() - started
            if set(contact) != {"foreground", "background"} or info["collision"] != any(contact.values()):
                raise ValueError("Missing contact evidence from native environment step")
            seconds = (i + 1) * DT
            if info["timestamp"] != initial["time_s"] + seconds:
                raise ValueError("Native HUGSIM clock changed")
            rc, offset = map(float, env.route_completion)
            rows.append({
                "step": i + 1, "relative_time_s": seconds, "time_s": float(info["timestamp"]),
                "command_acc_steer_rate": command.tolist(), "ego_box": info["ego_box"],
                "ego_state": [*info["ego_box"][:2], info["ego_box"][6], info["ego_velo"], info["ego_steer"]],
                "actor_box": info["obj_boxes"][0],
                "actor_stats_ab_height_yaw_speed": env.planner.stats[aid].detach().cpu().tolist(),
                "actor_b2w": env.render_kwargs["planning"][0][aid].detach().cpu().tolist(),
                "front_contact": contact["foreground"], "background_contact": contact["background"],
                "route_offset_m": offset, "route_completion": rc,
                "route_far": offset > 10, "route_complete": rc >= 1,
                "terminated": bool(terminated), "truncated": bool(truncated), "reward": float(reward),
                "step_seconds": elapsed, "rgb": frame_identity(obs),
            })
            if terminated or truncated:
                break
    end = rows[-1]
    complete_reason = [label for key, label in (("front_contact", "foreground_contact"),
                       ("background_contact", "background_contact"), ("route_far", "route_distance"),
                       ("route_complete", "route_complete"), ("truncated", "truncated")) if end[key]]
    return {"world": world, "init": initial, "steps": rows, "requested_steps": steps,
            "actual_steps": len(rows), "stop_conditions": complete_reason,
            "native_environment_class": type(env).__name__,
            "native_step_source": str(Path(inspect.getsourcefile(type(env).step)).resolve())}


def route_on_cpu(clear, track):
    poses, _ = road(clear["ground_parameters"])
    centers = poses[:, (2, 0), 3] * [1, -1]
    distances = np.hypot(track[:, None, 0] - centers[None, :, 0],
                         track[:, None, 1] - centers[None, :, 1])
    idx = distances.argmin(axis=1)
    return distances[np.arange(len(idx)), idx], (idx + 1) / (len(centers) * .9)


def actor_z_on_cpu(path, box, height):
    raw, cam_height = road(path)
    poses = raw[:-1]
    x, y = box[:2]
    coord = np.array([-y, 0., x])
    i = np.square(poses[:, 0, 3] - coord[0]) + np.square(poses[:, 2, 3] - coord[2])
    view = poses[i.argmin()]
    local = view[:3, :3].T @ (coord - view[:3, 3])
    local[1] = 0
    ground = (view[:3, :3] @ local + view[:3, 3])[1]
    return -float(np.float32(ground + cam_height + height))


def background_on_cpu(clear, track):
    points, tree = static_checkpoint(clear["scene_model"])
    poses, _ = road(clear["ground_parameters"])
    start_rotation = np.radians(clear["yaml"]["start_euler"])
    contact = []
    for x, y, yaw, _, _ in track:
        index = np.argmin(np.square(poses[:, 0, 3] + y) + np.square(poses[:, 2, 3] - x))
        reference = poses[index]
        center = np.array([-y, 0., x])
        local = reference[:3, :3].T @ (center - reference[:3, 3])
        local[1] = 0.
        center[1] = (reference[:3, :3] @ local + reference[:3, 3])[1]
        frame = Rotation.from_euler("XYZ", [start_rotation[0], -yaw, start_rotation[2]]).as_matrix()
        points_local = (points[tree.query_ball_point(center, 2.5)] - center) @ frame
        inside = ((np.abs(points_local[:, 0]) < .8) & (np.abs(points_local[:, 2]) < 1.5)
                  & (points_local[:, 1] > 0) & (points_local[:, 1] < 1.5))
        contact.append(bool(inside.sum() > 100))
    return np.asarray(contact)


def compare_arm(arm, case, template, clear, legal_commands):
    """Compare only actual native steps to the independently integrated counterfactual."""
    rows = arm["steps"]
    actual = np.asarray([arm["init"]["ego_state"], *[r["ego_state"] for r in rows]])
    commands = np.asarray([r["command_acc_steer_rate"] for r in rows])
    if not np.array_equal(commands, legal_commands[:len(rows)]):
        raise ValueError("Native environment did not take the frozen numeric controls")
    predicted = integrate(initial_ego(template), commands)
    tick = np.arange(len(actual)) * DT
    dims = case["actor_boxes_prefix"][arm["world"]][-1][3:6]
    boxes = actor_boxes(template, dims, tick)[WORLDS.index(arm["world"])]
    native_actor = np.asarray([arm["init"]["actor_box"], *[r["actor_box"] for r in rows]])
    boxes[:, 2] = [actor_z_on_cpu(clear["ground_parameters"], box, case["actor_asset_mount_height"])
                   for box in boxes]
    actor_error = boxes - native_actor
    actor_error[:, 6] = np.arctan2(np.sin(actor_error[:, 6]), np.cos(actor_error[:, 6]))
    hits, clearance = evaluate_tracks(predicted, [boxes])
    _, native_margin = evaluate_tracks(actual, [native_actor])
    native_mask = np.asarray([r["front_contact"] for r in rows])
    ego_error = np.abs(predicted - actual).max(axis=0)
    route_m, completion = route_on_cpu(clear, predicted)
    expected_background = background_on_cpu(clear, predicted)[1:]
    actual_background = [x["background_contact"] for x in rows]
    route_error = np.max(np.abs(route_m[1:] - [r["route_offset_m"] for r in rows]))
    completion_error = np.max(np.abs(completion[1:] - [r["route_completion"] for r in rows]))
    actual_path = np.r_[0., np.cumsum(np.linalg.norm(np.diff(actual[:, :2], axis=0), axis=1))]
    predicted_path = np.r_[0., np.cumsum(np.linalg.norm(np.diff(predicted[:, :2], axis=0), axis=1))]
    per = []
    for i, step in enumerate(rows, 1):
        true_terminator = any(step[k] for k in ("front_contact", "background_contact", "route_far", "route_complete"))
        reward = 1000 if step["route_complete"] else -50 if step["route_far"] else -100 if (
            step["front_contact"] or step["background_contact"]) else 0
        per.append({
            "relative_time_s": float(tick[i]), "native_path_m": float(actual_path[i]),
            "cpu_path_m": float(predicted_path[i]), "cpu_ego": predicted[i].tolist(),
            "cpu_actor_box": boxes[i].tolist(), "native_geometry_signed_clearance_m": float(native_margin[0, i]),
            "cpu_signed_clearance_m": float(clearance[0, i]), "cpu_foreground_contact": bool(hits[0, i]),
            "cpu_background_contact": bool(expected_background[i - 1]),
            "cpu_route_offset_m": float(route_m[i]), "cpu_route_completion": float(completion[i]),
            "native_termination_matches_flags": (step["terminated"] == true_terminator
                                                  and not step["truncated"] and step["reward"] == reward),
        })
    full_ego = integrate(initial_ego(template), legal_commands)
    full_tick = np.arange(len(full_ego)) * DT
    full_npc = actor_boxes(template, dims, full_tick)[WORLDS.index(arm["world"])]
    full_hit, _ = evaluate_tracks(full_ego, [full_npc])
    cpu_hits = np.flatnonzero(full_hit[0, 1:]) + 1
    windows = {}
    for horizon in (4, 6):
        limit = round(horizon / DT)
        if limit > len(legal_commands):
            continue
        present = rows[:limit]
        native_hits = [x["relative_time_s"] for x in present if x["front_contact"]]
        windows[f"h{horizon}"] = {
            "observed_steps": len(present), "reached_window_end": len(present) == limit,
            "native_foreground_contact_s": min(native_hits) if native_hits else None,
            "native_distance_until_stop_or_window_m": float(actual_path[len(present)]),
            "cpu_full_window_first_foreground_contact_s": (
                float(full_tick[cpu_hits[0]]) if len(cpu_hits) and cpu_hits[0] <= limit else None),
            "right_censored_by_native_environment": len(present) < limit and not native_hits,
        }
    return {
        "max_abs_ego_state_error": ego_error.tolist(),
        "max_abs_actor_box_error": np.abs(actor_error).max(axis=0).tolist(),
        "max_abs_path_error_m": float(np.abs(actual_path - predicted_path).max()),
        "max_abs_clearance_error_m": float(np.abs(native_margin - clearance).max()),
        "native_foreground_mismatches": int(np.count_nonzero(native_mask != hits[0, 1:])),
        "native_background_mismatches": int(np.count_nonzero(np.asarray(actual_background) != expected_background)),
        "native_route_offset_max_delta_m": float(route_error), "native_route_completion_max_delta": float(completion_error),
        "native_termination_mismatches": sum(not p["native_termination_matches_flags"] for p in per),
        "actual_path_m": float(actual_path[-1]), "windows": windows, "rows": per,
    }


@lru_cache(maxsize=1)
def static_bank():
    bank = read(PILOT / "inputs/world-pairs/worlds.json")
    return {item["scenario"]: item for item in bank}


def run_case(core, template, case, out, seconds):
    import torch

    scratch = out / "native-scenes" / case["id"]
    wrapper, setup, model = start_environment(core, case, scratch)
    env = wrapper.unwrapped
    try:
        prefix = observe_prefix(env, case)
        commands = source_controls(initial_ego(template)[3], round(seconds / DT))
        clear = static_bank()[case["clear"]["scenario_id"]]
        static_cpu, _ = static_checkpoint(clear["scene_model"])
        static_native = env.points.detach().cpu().numpy()
        static_identity = {
            "exact_native_and_cpu_bgp_points": np.array_equal(static_native, static_cpu),
            "native_count": len(static_native), "cpu_count": len(static_cpu),
            "native_sha256": sha256(np.ascontiguousarray(static_native)).hexdigest(),
            "scene_ply_sha256": digest(scratch / "scene.ply"), "ground_ply_sha256": digest(scratch / "ground.ply"),
            "checkpoint": str(model / "scene.pth"), "ground_parameters": clear["ground_parameters"],
        }
        arms = {}
        for j, action in enumerate(ACTIONS):
            same_controls = commands[j]
            arms[action] = {}
            for world in WORLDS:
                arm = run_arm(env, case, world, lambda i, *_: same_controls[i], len(same_controls))
                arm["action"] = action
                arm["parity"] = compare_arm(arm, case, template, clear, same_controls)
                arms[action][world] = arm
                print(f"{case['id']} {action}/{world} native_steps={len(arm['steps'])} stops={arm['stop_conditions']}",
                      flush=True)
        first = [a["init"] for labels in arms.values() for a in labels.values()]
        matching_initial = all(all(init[key] == first[0][key] for key in (
            "ego_state", "ego_box", "actor_focal_b2w", "actor_box", "cameras", "rgb"))
                               for init in first)
        exact = {}
        for action, result in arms.items():
            slow, fast = (result[key]["steps"] for key in WORLDS)
            common_steps = min(len(slow), len(fast))
            exact[action] = {"common_steps": common_steps, "ego_exact": all(
                slow[k]["ego_state"] == fast[k]["ego_state"] for k in range(common_steps))}
        return {"status": "native_env_steps_recorded", "case_id": case["id"], "pair_id": case["pair_id"],
                "group": template["group"], "gap_kind": template["gap_kind"],
                "binding_sha256": digest(BINDING), "source_code_sha256": digest(Path(__file__)),
                "seconds": seconds, "clock_s": DT, "initialized_seconds": setup, "arms": arms,
                "static_provenance": static_identity, "prefix": prefix,
                "focal_all_arms_rgb_and_geometry_exact": matching_initial, "common_numeric_ego": exact,
                "torch_version": str(torch.__version__), "cuda_abi": torch.version.cuda}
    finally:
        wrapper.close()


def accepted(record):
    if (record["status"] != "native_env_steps_recorded" or not record["focal_all_arms_rgb_and_geometry_exact"]
            or not record["static_provenance"]["exact_native_and_cpu_bgp_points"]
            or not all(item["ego_exact"] for item in record["common_numeric_ego"].values())):
        return False
    return all(
        max(parity["max_abs_ego_state_error"]) < 1e-7
        and max(parity["max_abs_actor_box_error"]) < ATOL
        and parity["max_abs_clearance_error_m"] < ATOL
        and parity["native_route_offset_max_delta_m"] < 1e-7
        and parity["native_route_completion_max_delta"] < 1e-10
        and not any(parity[name] for name in (
            "native_foreground_mismatches", "native_background_mismatches", "native_termination_mismatches"))
        for pair in record["arms"].values() for arm in pair.values() for parity in (arm["parity"],)
    )


def assemble(out, seconds):
    ids = [x["id"] for x in read(BINDING)["samples"]]
    rows, missing = {}, []
    for case_id in ids:
        file = out / "cases" / case_id / f"native-{seconds}s.json"
        if file.is_file():
            row = read(file)
            if row["seconds"] != seconds or row["binding_sha256"] != digest(BINDING):
                raise ValueError(f"Native receipt changed identity: {file}")
            rows[case_id] = row
        else:
            missing.append(case_id)
    accepted_ids = [case_id for case_id, row in rows.items() if accepted(row)]
    arms = [arm for case in rows.values() for pair in case["arms"].values() for arm in pair.values()]
    summary = {
        "status": ("accepted" if len(accepted_ids) == len(ids) else "incomplete_or_failed"),
        "window_s": seconds, "clock_s": DT, "expected_cases": len(ids), "recorded_cases": len(rows),
        "accepted_cases": accepted_ids, "failed_cases": sorted(rows.keys() - set(accepted_ids)),
        "missing_cases": missing, "native_arms": len(arms), "native_steps": sum(a["actual_steps"] for a in arms),
        "stop_condition_counts": dict(Counter(condition for arm in arms for condition in arm["stop_conditions"])),
        "arm_receipts": {case_id: {"path": str(out / "cases" / case_id / f"native-{seconds}s.json"),
                                    "sha256": digest(out / "cases" / case_id / f"native-{seconds}s.json")}
                         for case_id in rows},
    }
    write_local(out / f"acceptance-{seconds}s.json", summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("plan", "run", "assemble"))
    p.add_argument("--cases", nargs="+")
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--seconds", type=int, default=4, choices=(4, 6))
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    args = p.parse_args()
    if not args.output.resolve().is_relative_to(OUTPUT):
        raise ValueError("Use project-local native-world outputs")
    if args.stage == "assemble":
        print(assemble(args.output, args.seconds))
        return
    roster = load_inputs(args.cases, args.rank, args.shards)
    if args.stage == "plan":
        print(f"{len(roster)} frozen cases, {4 * len(roster)} native arms, maximum {4 * len(roster) * args.seconds * 4} steps")
        print(" ".join(row["id"] for row, _ in roster))
        return
    if not os.environ.get("CUDA_VISIBLE_DEVICES") or not roster:
        raise ValueError("Bind one explicitly assigned GPU and pass a nonempty case shard")
    import qwen_hugsim as core
    import torch

    configure(core, args.rank, "world-motion-env")
    for template, case in roster:
        final = args.output / "cases" / case["id"] / f"native-{args.seconds}s.json"
        final.parent.mkdir(parents=True, exist_ok=True)
        with final.with_suffix(".lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            if final.is_file():
                receipt = read(final)
                if (receipt["source_code_sha256"] != digest(Path(__file__))
                        or receipt["binding_sha256"] != digest(BINDING)):
                    raise ValueError(f"Native receipt version changed: {final}")
            else:
                receipt = run_case(core, template, case, args.output, args.seconds)
                write_local(final, receipt)
            print(f"{case['id']} parity={accepted(receipt)} receipt={final}", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    if args.shards == 1:
        assemble(args.output, args.seconds)


if __name__ == "__main__":
    main()
