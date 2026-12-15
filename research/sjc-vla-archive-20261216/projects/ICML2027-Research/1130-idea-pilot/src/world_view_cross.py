"""Round-trip injected inputs through the strict world-pair CPU physics backend."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from qwen_cohort import digest, read, write_local
from world_view_inputs import DT, ROOT, WORLDS, require
from world_view_render import cases_for
from world_pair_physics import actor_states, controls_for_native, evaluate_pair, library, signed_margin, step_ego


def ego_from_case(case):
    state = case["ego_states_prefix"][-1]
    box = state["ego_box"]
    return np.asarray([box[0], box[1], box[6], state["ego_velo"], case["steering"]], dtype=np.float64)


def documented_step_error(case, ego):
    previous = case["ego_states_prefix"][-2]
    expected = case["ego_states_prefix"][-1]
    pbox, ebox = previous["ego_box"], expected["ego_box"]
    # Express the two observed endpoints in the native bicycle equations.
    # Use the recovered final steer as a constant command within that step.
    initial = np.asarray([pbox[0], pbox[1], pbox[6], previous["ego_velo"], ego[4]])
    computed = step_ego(initial, [expected["accelerate"], 0.0])
    return float(np.max(np.abs(computed - ego)))


def validate_case(case):
    worlds, pairs = library()
    pair = pairs[case["pair_id"]]
    require(pair["control"] == case["clear"]["scenario_id"]
            and pair["treatment"] == case["traffic"]["scenario_id"], "Natural pair ID changed")
    clear, traffic = [worlds[j] for j in pair["world_indices"]]
    steps = np.arange(case["decision_step"] + 1)
    require(not actor_states(clear, steps).size, "Natural clear world unexpectedly populated")
    actual = actor_states(traffic, steps)
    expected = np.asarray(case["traffic_boxes_prefix"])
    delta = float(np.max(np.abs(actual[..., :2] - expected[..., :2])))
    require(delta < 2e-4 and np.array_equal(actual[..., 3:], expected[..., 3:]), "CPU actor paths disagree")
    margins = [signed_margin([s["ego_box"][0], s["ego_box"][1], s["ego_box"][6]], a)
               for s, (a,) in zip(case["ego_states_prefix"], actual, strict=True)]
    require(min(margins) > 0, "Historical shared prefix already contacts the added actor")
    ego = ego_from_case(case)
    dynamics_error = documented_step_error(case, ego)
    require(dynamics_error < 1e-8, "Injected steering does not reconstruct the recorded preceding step")
    return {"case_id": case["id"], "pair_id": pair["pair_id"], "t0_s": float(steps[-1] * DT),
            "injected_ego_fwd_left_yaw_speed_right_steer": ego.tolist(),
            "traffic_xy_max_delta_m": delta, "prefix_minimum_clearance_m": min(margins),
            "historical_bicycle_replay_max_abs": dynamics_error}


def evaluate_actions(case, seconds, background):
    preflight = validate_case(case)
    path = ROOT / "rendered" / case["id"]
    action_file = path / "ACTIONS.json"
    action_block = read(action_file)
    require(action_block["case_id"] == case["id"] and action_block["pair_id"] == case["pair_id"]
            and action_block["render_receipt_sha256"] == digest(path / "RENDER.json"),
            "Commanded actions do not belong to this paired image history")
    ego = np.asarray(preflight["injected_ego_fwd_left_yaw_speed_right_steer"])
    cases = []
    for action in action_block["actions"]:
        started = perf_counter()
        controls = controls_for_native(action["native_trajectory"], ego, horizon_s=seconds)
        frozen_at = perf_counter()
        actual = evaluate_pair(case["pair_id"], controls, ego, t0_s=preflight["t0_s"],
                               include_background=background)
        cells = {}
        for world, trial in zip(WORLDS, actual["worlds"], strict=True):
            foreground = trial["minimum_foreground_clearance_m"]
            cells[world] = {"scenario": trial["scenario"], "first_foreground_contact_s": trial["first_foreground_contact_s"],
                            "first_stop_s": trial["first_stop_s"], "min_foreground_clearance_m": foreground if np.isfinite(foreground) else None,
                            "path_length_until_stop_m": trial["path_length_until_stop_m"],
                            "longitudinal_until_stop_m": trial["longitudinal_until_stop_m"],
                            "foreground_contact": trial["foreground_contact"].tolist(),
                            "actor_boxes": trial["actor_boxes"].tolist()}
        cases.append({
            "origin_world": action["world"], "head": action["head"], "seed": action["seed"],
            "shared_control_sequence": controls.tolist(), "time_s": actual["time_s"].tolist(),
            "world_ego_poses": actual["ego"].tolist(), "route_distance_m": actual["route_distance_m"].tolist(),
            "route_completion_proxy": actual["route_completion_proxy"].tolist(),
            "background_contact": actual["background_contact"].tolist() if background else None,
            "tested_worlds": cells, "control_s": frozen_at - started, "evaluation_s": perf_counter() - frozen_at,
        })
    write_local(path / "CPU_CROSS.json", {**preflight, "head_conditioned_actions": cases,
                "horizon_s": seconds, "background_contact_enabled": background,
                "controls": "native plan tracked by corrected-heading iLQR once per action and reused in both worlds",
                "score": "closed-form 4 Hz HUGSIM model, foreground rectangles, and native route stopping proxy",
                "actions_sha256": digest(action_file)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight", "cross"))
    parser.add_argument("--manifest", type=Path, default=ROOT / "manifest.json")
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--horizon", type=float, default=4.0)
    parser.add_argument("--include-background", action="store_true")
    args = parser.parse_args()
    require(0 <= args.rank < args.shards, "Invalid shard")
    roster = cases_for(args.manifest, args.cases, args.rank, args.shards)
    if args.command == "preflight":
        rows = [validate_case(case) for case in roster]
        write_local(ROOT / f"cpu-preflight-{args.rank:03d}.json",
                    {"manifest_sha256": digest(args.manifest), "passed": len(rows), "cases": rows})
        print(f"CPU physics input preflight: {len(rows)} cases", flush=True)
    else:
        for case in roster:
            evaluate_actions(case, args.horizon, args.include_background)
            print(f"Crossed identical numeric controls in both worlds: {case['id']}", flush=True)


if __name__ == "__main__":
    main()
