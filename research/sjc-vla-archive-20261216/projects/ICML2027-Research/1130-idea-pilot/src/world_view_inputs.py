"""Freeze late HUGSIM world-view pairs using recorded clear-world ego and native YAML actors."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import pickle

import numpy as np
import yaml

from qwen_cohort import BATCH1, PILOT, digest, read, write_local


ROOT = PILOT / "inputs/world-views"
DATA = Path("/mnt/data/hugsim")
POPULATION = BATCH1 / "resources/hugsim.json"
BATCH_INDEX = BATCH1 / "work/sdk20-rerun/accepted/hugsim/attempt-000/rollout-index.json"
PAIR_BANK = PILOT / "inputs/world-pairs/pairs.json"
HUG_SOURCE = Path("/mnt/workspace/ReCogDrive/1104-hugsim_core_workflow_evaluation/vendor/"
                  "HUGSIM-62c690d39fd90020e68a196bd8bcc1c4d4191f2e")
DT = 0.25
FIRST_STEP = 8
LAST_STEP = 32
HEAD = "il"
SEED = 20261121
EXPOSURES = (6, 4, 2, 0)
CAMERAS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT")
WORLDS = ("clear", "traffic")
YAML_ONLY_TRAFFIC_FIELDS = {"mode", "plan_list"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_yaml(path):
    return yaml.safe_load(path.read_text())


def yaml_inputs(case):
    path = Path(case["source"]["path"])
    require(path.resolve().is_relative_to(DATA / "scenarios/compatible") and digest(path) == case["source"]["sha256"],
            f"Unexpected YAML source: {path}")
    return load_yaml(path)


def background_key(config):
    return {name: value for name, value in config.items() if name not in YAML_ONLY_TRAFFIC_FIELDS}


def is_constant_traffic(config):
    rows = config["plan_list"]
    return (len(rows) == 1 and not config["load_HD_map"]
            and all(len(actor) == 8 and actor[6] == "ConstantPlanner" and actor[7] == {} for actor in rows))


def pair_catalog():
    catalog = {case["scenario_id"]: case for case in read(POPULATION)}
    strict_pairs = [row for row in read(PAIR_BANK) if row["classification"] == "empty_vs_single"
                    and row["config_exact"] and not row["exclusion_reasons"]
                    and row["added_actor"]["planner"] == "ConstantPlanner"]
    require(len(strict_pairs) == len({row["pair_id"] for row in strict_pairs}) == 196,
            "Late views must bind to the frozen strict 196-pair bank")
    pairs = []
    for pair in strict_pairs:
        clear_case, traffic_case = catalog[pair["control"]], catalog[pair["treatment"]]
        clear, traffic = yaml_inputs(clear_case), yaml_inputs(traffic_case)
        group = clear_case["reconstruction"]
        require(group == traffic_case["reconstruction"] and not clear["plan_list"] and is_constant_traffic(traffic)
                and background_key(clear) == background_key(traffic), f"Unexpected pair YAML {pair['pair_id']}")
        pairs.append((group, clear_case, traffic_case, clear, traffic, pair["pair_id"]))
    return pairs


def actor_dimensions(dataset, rows):
    base = load_yaml(DATA / "configs" / f"{dataset}_base.yaml")
    root = Path(base["realcar_path"].replace("${oc.env:HUGSIM_DATA_ROOT}", str(DATA)))
    assets = [root / row[5] for row in rows]
    require(all(asset.resolve().is_relative_to(DATA) for asset in assets), "Actor checkpoint outside HUGSIM assets")
    dimensions = [read(asset / "wlh.json") for asset in assets]
    require(all(len(wlh) == 3 and all(0 < dim < 20 for dim in wlh) for wlh in dimensions), "Invalid actor dimensions")
    return np.asarray(dimensions), assets


def traffic_boxes(rows, dimensions, steps):
    """CPU transcription of ConstantPlanner with two original reset updates."""
    state = np.asarray([row[:5] for row in rows], dtype=np.float32)
    output = np.zeros((steps + 1, len(rows), 7), dtype=np.float64)
    output[..., 3:6] = dimensions
    for index in range(steps + 2):
        state[:, 0] -= state[:, 4] * np.sin(state[:, 3]) * DT
        state[:, 1] += state[:, 4] * np.cos(state[:, 3]) * DT
        if index:
            # IMU box columns are native b, -a, -height, width, length, height, yaw.
            output[index - 1, :, 0] = state[:, 1]
            output[index - 1, :, 1] = -state[:, 0]
            output[index - 1, :, 6] = state[:, 3]
    return output


def overlaps(ego, actor):
    """Closed-rectangle intersection in the same horizontal box convention as env.step."""
    angles = np.asarray([ego[6], actor[6]])
    forward = np.stack([np.cos(angles), np.sin(angles)], axis=-1)
    lateral = forward[:, [1, 0]] * [-1, 1]
    axes = np.concatenate((forward, lateral))
    delta = np.abs(axes @ (ego[:2] - actor[:2]))
    radius = (np.abs(axes @ forward.T) @ (np.asarray([ego[4], actor[4]]) / 2)
              + np.abs(axes @ lateral.T) @ (np.asarray([ego[3], actor[3]]) / 2))
    return bool(np.all(delta <= radius + 1e-7))


def archived_rollouts():
    index = read(BATCH_INDEX)
    return {row["case"]["scenario_id"]: row for row in index
            if row["case"]["model"] == f"qwen-{HEAD}" and row["case"]["seed"] == SEED}


def verify_physics_archive(row):
    episode = Path(row["episode"])
    receipt = read(episode / "COMPLETE.json")
    path = episode / "data.pkl"
    require(digest(path) == receipt["data_sha256"], f"Physical archive digest mismatch: {path}")
    frames = pickle.loads(path.read_bytes())[0]["frames"]
    require(len(frames) == receipt["frames"], f"Physical archive incomplete: {path}")
    return episode, frames, receipt


def logged_trace(episode, row, frames):
    path = episode / "inference.jsonl"
    require(digest(path) == row["evidence"]["inference_sha256"], f"Qwen trace digest mismatch: {path}")
    with path.open("r", encoding="utf-8") as stream:
        trace = [json.loads(line) for line in stream]
    require(len(trace) == len(frames), f"Qwen trace length mismatch: {path}")
    states = [item["input"]["ego_observation"] for item in trace]
    for step, (state, logged) in enumerate(zip(states, trace, strict=True)):
        require(logged["decision_step"] == step and state["timestamp"] == step * DT
                and logged["timestamp_us"] == step * 250_000, f"Unexpected input clock: {path}")
        if step:
            previous = frames[step - 1]
            require(state["ego_box"] == previous["ego_box"] and not previous["collision"],
                    f"No preceding live clear pose: {path}:{step}")
    return trace, states


def reconstituted_steering(states, step, wheelbase):
    prev, focal = states[step - 1], states[step]
    speed = focal["ego_velo"]
    require(abs(speed) > 0.15, "Input steering is underdetermined at near-zero speed")
    heading_change = -(focal["ego_box"][6] - prev["ego_box"][6])
    return float(np.arctan(heading_change * wheelbase / (DT * speed)))


def verify_traffic_clock(predicted, frames):
    comparable = min(len(frames), len(predicted) - 1)
    require(comparable > 0, "No recorded traffic clock to compare")
    centers, headings = [], []
    for i in range(comparable):
        expected = predicted[i + 1]
        actual = np.asarray(frames[i]["obj_boxes"])
        require(frames[i]["time_stamp"] == (i + 1) * DT and expected.shape == actual.shape,
                "Native actor count or clock differs")
        centers.append(np.max(np.abs(expected[:, :2] - actual[:, :2])))
        headings.append(np.max(np.abs(np.angle(np.exp(1j * (expected[:, 6] - actual[:, 6]))))))
        require(np.array_equal(expected[:, 3:6], actual[:, 3:6]), "Native actor dimensions differ")
    maximum = float(max(centers)), float(max(headings))
    require(maximum[0] < 2e-4 and maximum[1] < 1e-6, f"Native actor clock disagrees: {maximum}")
    return {"compared_post_steps": comparable, "max_xy_error_m": maximum[0], "max_yaw_error_rad": maximum[1]}


@dataclass(frozen=True)
class Selection:
    priority: tuple
    value: dict


def candidate(pair, index, wheelbase):
    group, clear_case, traffic_case, _, traffic_yaml, pair_id = pair
    clear_name, traffic_name = clear_case["scenario_id"], traffic_case["scenario_id"]
    source_row = index[clear_name]
    episode, frames, receipt = verify_physics_archive(source_row)
    trace, states = logged_trace(episode, source_row, frames)
    require(all(not frame["obj_boxes"] for frame in frames), f"Clear source has actors: {episode}")
    _, traffic_frames, _ = verify_physics_archive(index[traffic_name])
    dimensions, assets = actor_dimensions(traffic_case["dataset"], traffic_yaml["plan_list"])
    horizon = min(LAST_STEP, len(states) - 1)
    boxes = traffic_boxes(traffic_yaml["plan_list"], dimensions, max(horizon, 1))
    clock = verify_traffic_clock(boxes, traffic_frames)
    candidates = []
    for step in range(horizon + 1):
        ego = np.asarray(states[step]["ego_box"], dtype=np.float64)
        if any(overlaps(ego, actor) for actor in boxes[step]):
            break
        if step < FIRST_STEP or abs(states[step]["ego_velo"]) <= 0.15:
            continue
        delta = boxes[step, :, :2] - ego[:2]
        forward = delta @ np.array([np.cos(ego[6]), np.sin(ego[6])])
        left = delta @ np.array([-np.sin(ego[6]), np.cos(ego[6])])
        valid = np.flatnonzero((forward >= 5) & (forward <= 28) & (np.abs(left) <= 5))
        if not len(valid):
            continue
        score = np.abs(forward - 12) + 1.5 * np.abs(left)
        actor = valid[np.argmin(score[valid])]
        pri = float(score[actor]), step, group, clear_name, traffic_name
        indexed_exposures = [step - off for off in EXPOSURES]
        evidence = {
            "group": group, "pair_id": pair_id, "decision_step": step, "clear": clear_case, "traffic": traffic_case,
            "simulator_seed": receipt["simulator_seed"], "reference_action_seed": trace[step]["action_seed"],
            "input_processed_sha256": trace[step]["processed_input_sha256"],
            "source": {"path": str(episode), "trace_sha256": source_row["evidence"]["inference_sha256"],
                       "physics_sha256": receipt["data_sha256"], "traffic_archive": index[traffic_name]["episode"]},
            "exposure_steps": indexed_exposures, "ego_states_prefix": states[:step + 1],
            "traffic_boxes_prefix": boxes[:step + 1].tolist(), "traffic_clock_check": clock,
            "steering": reconstituted_steering(states, step, wheelbase),
            "actor_assets": [str(asset) for asset in assets], "actor_visibility_prior": {
                "actor": int(actor), "forward_m": float(forward[actor]), "left_m": float(left[actor]), "rank": pri[0]},
            "timing": {"seconds_per_step": DT, "native_reset_updates": 2},
        }
        candidates.append(Selection(pri, evidence))
    return min(candidates, key=lambda picked: picked.priority, default=None)


def freeze(target, limit):
    groups = pair_catalog()
    index = archived_rollouts()
    kin = load_yaml(HUG_SOURCE / "configs/sim/kinematic.yaml")
    require(kin["dt"] == DT, "Unexpected native physics clock")
    wheelbase = kin["Lr"] + kin["Lf"]
    results, rejected = [], []

    def evaluate(pair):
        try:
            return candidate(pair, index, wheelbase), None
        except (ValueError, OSError, KeyError, IndexError) as error:
            return None, {"clear": pair[1]["scenario_id"], "traffic": pair[2]["scenario_id"], "error": str(error)}

    with ThreadPoolExecutor(max_workers=8) as pool:
        for result, error in pool.map(evaluate, groups):
            if result:
                results.append(result)
            if error:
                rejected.append(error)
    chosen, seen = [], set()
    for result in sorted(results, key=lambda candidate: candidate.priority):
        case = result.value
        if case["group"] not in seen:
            seen.add(case["group"])
            case["id"] = f"p{len(chosen):02d}-{case['group'].replace('/', '-')}-t{case['decision_step']:02d}"
            chosen.append(case)
        if len(chosen) >= limit:
            break
    require(chosen, f"No eligible late world views. First failures: {rejected[:3]}")
    value = {
        "schema": 1, "palette": "native HUGSIM scene and ConstantPlanner YAML, with empty counterpart",
        "profile": "SDK 2.0, corrected_heading_v1, 4 native 2Hz camera exposures per scene and branch",
        "selection": "steps 8..32, all prefix ego/traffic rectangles disjoint, nearest forward actor rank, one per reconstruction",
        "source_population": str(POPULATION), "source_population_sha256": digest(POPULATION),
        "natural_pair_bank": str(PAIR_BANK), "natural_pair_bank_sha256": digest(PAIR_BANK),
        "candidate_yaml_pairs": len(groups), "eligible_pairs": len(results), "rejected_validation": rejected,
        "cases": chosen,
    }
    require(not target.exists() or read(target) == value, f"Existing frozen manifest differs: {target}")
    if not target.exists():
        write_local(target, value)
    for case in chosen:
        q = case["actor_visibility_prior"]
        print(case["id"], case["clear"]["scenario_id"], case["traffic"]["scenario_id"],
              f"range={q['forward_m']:.1f}m lateral={q['left_m']:.1f}m", flush=True)
    print(f"Eligible {len(results)}/{len(groups)} YAML pairs, validation failures {len(rejected)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "manifest.json")
    parser.add_argument("--limit", type=int, default=8)
    args = parser.parse_args()
    require(args.limit > 0 and args.manifest.resolve().is_relative_to(ROOT), "Invalid world-view output")
    freeze(args.manifest, args.limit)


if __name__ == "__main__":
    main()
