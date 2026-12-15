"""Check 4 Hz oracle actor tracks inside the real HUGSIM environment."""

import argparse
from collections import Counter
from hashlib import sha256
import inspect
import os
from pathlib import Path
from time import monotonic

import numpy as np

from qwen_cohort import PILOT, digest, read, write_local
from world_gap_native_env import PATH_ATOL, TIMES, camera_shapes, physical_trace_check, when
from world_gap_shift_inputs import MANIFEST, load_cases
from world_motion_env_run import ATOL, frame_identity, native_contacts
from world_motion_inputs import WORLDS
from world_motion_physics_check import evaluate_tracks
from world_motion_render import native_actor
from world_pair_physics import DT, rollout_ego
from world_view_render import check_input, configure, restore_ego, start_environment


PANEL = PILOT / "results/motion-dynamic-cert/private-native-panel.json"
OUT = PILOT / "results/world-dynamic-native-validation"
REGIMES = ("shared", "independent")
ACTIONS = ("proceed", "yield45")
HORIZON_STEPS = 16


def interval_speeds(boxes):
    delta = np.diff(boxes[:, :2], axis=0)
    direction = np.column_stack((np.cos(boxes[:-1, 6]), np.sin(boxes[:-1, 6])))
    speeds = np.einsum("ij,ij->i", delta, direction) / DT
    if (np.any(speeds < -1e-8) or np.max(np.abs(delta - (speeds * DT)[:, None] * direction)) > PATH_ATOL
            or np.max(np.abs(np.diff(boxes[:, 6]))) > PATH_ATOL):
        raise ValueError("A frozen actor track changed heading or reversed")
    return speeds


def prepare():
    rows = read(PANEL)["rows"]
    official = sorted(read(MANIFEST)["cases"], key=lambda c: sha256(("dynamic-cert-panel-v1/" + c["id"]).encode()).digest())
    groups = set()
    first = []
    for item in official:
        if item["group"] not in groups:
            first.append(item["id"])
            groups.add(item["group"])
        if len(first) == 4:
            break
    if len(rows) != 4 or [row["id"] for row in rows] != first or len({row["group"] for row in rows}) != 4:
        raise ValueError("The four original hash-selected inputs changed")
    cases = {case["id"]: case for case in load_cases(first)}
    references = []
    for row in rows:
        case = cases[row["id"]]
        ego = np.asarray(row["ego_at_decision"])
        archive = case["ego_states_prefix"][-1]
        expected_ego = np.array([*archive["ego_box"][:2], archive["ego_box"][-1], archive["ego_velo"], case["steering"]])
        if not np.array_equal(row["sample_seconds"], TIMES) or not np.allclose(ego, expected_ego, rtol=0, atol=PATH_ATOL):
            raise ValueError("The dynamic panel no longer shares the public ego and 4 Hz clock")
        for name in ACTIONS:
            data = row["ego_actions"][name]
            numeric = np.asarray(data["controls_16_acceleration_steer_rate"])
            if (numeric.shape != (16, 2) or not np.allclose(rollout_ego(ego, numeric),
                    data["global_ego_xyyaw_speed_steer_17"], rtol=0, atol=PATH_ATOL)):
                raise ValueError("Dynamic panel ego command replay changed")
        for variant in REGIMES:
            for world in WORLDS:
                track = np.asarray(row["worlds"][variant][world]["global_boxes_xy_z_w_l_h_yaw_17"])
                anchor = np.asarray(case["actor_boxes_prefix"][world][-1])
                if (track.shape != (17, 7) or not np.isfinite(track).all()
                        or not np.allclose(track[:, (3, 4)], anchor[(3, 4),], rtol=0, atol=PATH_ATOL)
                        or not np.allclose(track[0, (0, 1, 6),], anchor[(0, 1, 6),], rtol=0, atol=PATH_ATOL)):
                    raise ValueError("Dynamic panel no longer shares the actor anchor and traffic geometry")
                interval_speeds(track)
        references.append((row, case))
    lock = {"status": "frozen_four_distinct_reconstructions", "ordered_ids": first, "panel_sha256": digest(PANEL),
            "input_manifest_sha256": digest(MANIFEST), "actions": list(ACTIONS), "regimes": list(REGIMES),
            "worlds": list(WORLDS), "time_s": TIMES.tolist(), "expected_native_arms": 32,
            "actor_advance": "piecewise mean speed supplied to original ConstantPlanner before each environment step"}
    path = OUT / "binding.json"
    if path.is_file() and lock != read(path):
        raise ValueError("A previously frozen dynamic native input changed")
    if not path.is_file():
        write_local(path, lock)
    return lock, references


def simulate(env, case, commands, expected_ego, actor, interval):
    import torch

    start = monotonic()
    archived = case["ego_states_prefix"][-1]
    restore_ego(env, archived, case["steering"])
    actor_id, = env.planner.stats
    if type(env.planner.controller[actor_id]).__name__ != "ConstantPlanner":
        raise ValueError("Unexpected native NPC controller")
    x, y, _, _, _, _, yaw = actor[0]
    mount = case["actor_asset_mount_height"]
    env.planner.stats[actor_id] = torch.tensor([-y, x, mount, yaw, interval[0]], dtype=torch.float32)
    native_actor(env, actor_id, actor[0], mount)
    focal = check_input(env, archived)
    obs = env._get_obs()
    initial = {"ego_world_state": [*focal["ego_box"][:2], focal["ego_box"][-1], focal["ego_velo"], focal["ego_steer"]],
               "actor_box": focal["obj_boxes"][0], "rgb": frame_identity(obs), "timestamp": float(focal["timestamp"])}
    steps = []
    with native_contacts() as contact:
        for i, (command, speed) in enumerate(zip(commands, interval, strict=True), 1):
            env.planner.stats[actor_id][4] = float(speed)
            contact.clear()
            obs, reward, terminated, truncated, info = env.step({"acc": float(command[0]), "steer_rate": float(command[1])})
            if (set(contact) != {"foreground", "background"} or any(contact.values()) != info["collision"]
                    or info["timestamp"] != initial["timestamp"] + i * DT or len(info["obj_boxes"]) != 1):
                raise ValueError("Native clock, actor count or collision observables changed")
            completion, offset = map(float, env.route_completion)
            steps.append({"step": i, "timestamp": float(info["timestamp"]), "interval_actor_speed_m_s": float(speed),
                          "control_acc_m_s2_steer_rate_rad_s": command.tolist(),
                          "world_ego_state": [*info["ego_box"][:2], info["ego_box"][-1], info["ego_velo"], info["ego_steer"]],
                          "actor_box": info["obj_boxes"][0], "front": contact["foreground"],
                          "background": contact["background"], "route_completion": completion, "route_offset_m": offset,
                          "offroute": offset > 10, "route_success": completion >= 1, "reward": float(reward),
                          "terminated": bool(terminated), "truncated": bool(truncated), "render_shapes": camera_shapes(obs)})
            if terminated or truncated:
                break
    xy = np.asarray([initial["ego_world_state"][:2], *[s["world_ego_state"][:2] for s in steps]])
    hit, _ = evaluate_tracks(expected_ego, [actor])
    if hit[0, 0]:
        raise ValueError("Dynamic panel starts in contact")
    actual = np.asarray([initial["actor_box"], *[s["actor_box"] for s in steps]])
    delta = actual - actor[:len(actual)]
    delta[:, 6] = np.arctan2(np.sin(delta[:, 6]), np.cos(delta[:, 6]))
    nominal = np.flatnonzero(hit[0])
    trace = {"initial": initial, "steps": steps, "native_length_m": float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()),
             "step_source": str(Path(inspect.getsourcefile(type(env).step)).resolve()),
             "elapsed_s": monotonic() - start, "native_first_contact_step": when(steps, "front"),
             "native_first_background_step": when(steps, "background"), "native_first_offroute_step": when(steps, "offroute"),
             "native_first_route_success_step": when(steps, "route_success"), "native_stops_at_step": len(steps),
             "oracle_first_contact_full_window_step": (int(nominal[0]) if len(nominal) else None),
             "oracle_foreground_censored": bool(len(nominal) and nominal[0] > len(steps)),
             "foreground_flags_exact": np.array_equal(hit[0, 1:len(actual)], [s["front"] for s in steps]),
             "actor_xy_max_delta_m": float(np.abs(delta[:, :2]).max()),
             "actor_yaw_max_delta_rad": float(np.abs(delta[:, 6]).max()),
             "actor_wl_exact": bool(np.count_nonzero(delta[:, 3:5]) == 0)}
    trace.update(physical_trace_check(trace, expected_ego))
    return trace


def run_case(core, row, case):
    scratch = OUT / "native-scenes" / row["id"]
    wrapper, setup, _ = start_environment(core, case, scratch)
    try:
        traces = []
        shared_rgb = None
        for variant in REGIMES:
            for world in WORLDS:
                track = np.asarray(row["worlds"][variant][world]["global_boxes_xy_z_w_l_h_yaw_17"])
                track[:, 5] = case["actor_boxes_prefix"][world][-1][5]
                speeds = interval_speeds(track)
                for name in ACTIONS:
                    action = row["ego_actions"][name]
                    commands = np.asarray(action["controls_16_acceleration_steer_rate"])
                    reference = np.asarray(action["global_ego_xyyaw_speed_steer_17"])
                    trace = simulate(wrapper.unwrapped, case, commands, reference, track, speeds)
                    if shared_rgb is not None and trace["initial"]["rgb"] != shared_rgb:
                        raise ValueError("Dynamic native sample changed focal camera RGB")
                    shared_rgb = trace["initial"]["rgb"]
                    traces.append({"regime": variant, "world": world, "action": name, **trace})
                    print(row["id"], variant, world, name, "steps", len(trace["steps"]), flush=True)
        return {"id": row["id"], "group": row["group"], "setup_s": setup, "traces": traces,
                "binding_sha256": digest(OUT / "binding.json"), "source_sha256": digest(Path(__file__))}
    finally:
        wrapper.close()


def assemble(lock):
    records, missing = [], []
    for token in lock["ordered_ids"]:
        path = OUT / "cases" / f"{token}.json"
        if not path.is_file():
            missing.append(token)
            continue
        item = read(path)
        if (item["binding_sha256"] != digest(OUT / "binding.json") or item["source_sha256"] != digest(Path(__file__))
                or item["id"] != token or len(item["traces"]) != 8):
            raise ValueError("Dynamic native result does not bind to the frozen code and input")
        records.append((path, item))
    traces = [trace for _, case in records for trace in case["traces"]]
    mismatches = sum(not t["native_stop_reward_logic_exact"] or not t["foreground_flags_exact"] or not t["actor_wl_exact"]
                     or t["native_ego_max_abs_delta"] > PATH_ATOL or t["native_distance_delta_m"] > PATH_ATOL
                     or t["actor_xy_max_delta_m"] > ATOL or t["actor_yaw_max_delta_rad"] > 1e-6 for t in traces)
    hits = Counter(t["regime"] for t in traces if t["native_first_contact_step"] is not None)
    result = {"status": "accepted" if not missing and not mismatches else "pending_or_mismatch", "missing_ids": missing,
              "expected_native_arms": 32, "native_arms": len(traces), "mismatching_arms": mismatches,
              "native_steps": sum(len(t["steps"]) for t in traces), "native_first_contacts_by_regime": dict(hits),
              "native_background_stops": sum(t["native_first_background_step"] is not None for t in traces),
              "native_offroute_stops": sum(t["native_first_offroute_step"] is not None for t in traces),
              "oracle_contacts_censored_by_other_stops": sum(t["oracle_foreground_censored"] for t in traces),
              "native_max_actor_xy_delta_m": max((t["actor_xy_max_delta_m"] for t in traces), default=0),
              "native_max_actor_yaw_delta_rad": max((t["actor_yaw_max_delta_rad"] for t in traces), default=0),
              "native_max_ego_delta": max((t["native_ego_max_abs_delta"] for t in traces), default=0),
              "receipt_sha256": {str(path): digest(path) for path, _ in records}}
    write_local(OUT / "acceptance.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "run", "assemble"))
    args = parser.parse_args()
    lock, references = prepare()
    if args.stage == "preflight":
        print(lock)
        return
    if args.stage == "run":
        if not os.environ.get("CUDA_VISIBLE_DEVICES"):
            raise ValueError("Native environment step requires an assigned accelerator")
        import qwen_hugsim as core
        import torch

        configure(core, 0, "world-dynamic-native-validation")
        for row, case in references:
            output = OUT / "cases" / f"{row['id']}.json"
            if not output.is_file():
                write_local(output, run_case(core, row, case))
            torch.cuda.empty_cache()
    print(assemble(lock))


if __name__ == "__main__":
    main()
