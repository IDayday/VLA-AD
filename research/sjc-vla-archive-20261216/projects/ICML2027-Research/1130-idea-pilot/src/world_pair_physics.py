"""Render-free HUGSIM bicycle dynamics and two-world foreground contact."""

import argparse
import ast
from functools import lru_cache
from pathlib import Path
import pickle
import sys

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as SCR
import yaml

from feedback_data import save_json
from world_pair_build import OUT, SOURCE, read_json, sha

DT = 0.25
KINEMATIC = SOURCE / "configs/sim/kinematic.yaml"
ENVIRONMENT = SOURCE / "sim/hugsim_env/envs/hug_sim.py"
ACTOR_CONTROLLER = SOURCE / "sim/utils/agent_controller.py"
EGO_WIDTH, EGO_LENGTH, EGO_HEIGHT = 1.6, 3.0, 1.5
FROZEN = SOURCE.parents[1] / "frozen_code/r006"


@lru_cache(maxsize=2)
def library(root=OUT):
    root = Path(root)
    return read_json(root / "worlds.json"), {p["pair_id"]: p for p in read_json(root / "pairs.json")}


@lru_cache(maxsize=1)
def wheelbase():
    config = yaml.safe_load(KINEMATIC.read_text())
    if config["dt"] != DT:
        raise ValueError("Frozen HUGSIM integration interval changed")
    return config["Lf"] + config["Lr"]


def start_ego(world):
    """HUGSIM global forward/left (x=b,y=-a), ccw yaw, speed and right-positive steer."""
    obs, cfg = world["nonvisual"]["ego_observation"], world["yaml"]
    box = np.asarray(obs["ego_box"])
    ego = np.asarray([box[0], box[1], box[-1], obs["ego_velo"], cfg["start_steer"]])
    a, b = cfg["start_ab"]
    expected = np.asarray([b, -a, -np.radians(cfg["start_euler"][1]), cfg["start_velo"], cfg["start_steer"]])
    if not np.allclose(ego, expected, rtol=0, atol=1e-9):
        raise ValueError(f"Canonical ego state mismatch for {world['scenario']}")
    return ego


def step_ego(ego, control):
    """Apply one HUGSimEnv.step advance using the updated speed and steering."""
    x, y, yaw, speed, steer = ego
    acc, steer_rate = control
    speed = speed + acc * DT
    steer = steer + steer_rate * DT
    return np.array([
        x + speed * np.cos(yaw) * DT,
        y + speed * np.sin(yaw) * DT,
        yaw - speed * np.tan(steer) / wheelbase() * DT,
        speed, steer,
    ])


def rollout_ego(ego, controls):
    """Roll the controls once so the compared worlds receive exactly the same ego positions."""
    x = np.asarray(ego, dtype=np.float64)
    us = np.asarray(controls, dtype=np.float64)
    if x.shape != (5,) or us.ndim != 2 or us.shape[1] != 2 or not np.isfinite(x).all() or not np.isfinite(us).all():
        raise ValueError("Expected finite ego (5,) and controls (steps, 2)")
    poses = [x]
    for command in us:
        poses.append(step_ego(poses[-1], command))
    return np.asarray(poses)


@lru_cache(maxsize=1)
def corrected_controller():
    """Import the accepted controller and iLQR without initializing the renderer."""
    sys.path.insert(0, str(SOURCE))
    sys.path.insert(0, str(FROZEN))
    from hg_controller_diagnosis import corrected_control

    return corrected_control


def controls_for_native(native, ego, horizon_s=4.0):
    """Track one initial Qwen 10 Hz plan anchored in the world; hold endpoint beyond 5 s."""
    native = np.asarray(native, dtype=np.float64)
    if native.shape != (50, 3) or not np.isfinite(native).all():
        raise ValueError("Expected Qwen native plan at 0.1–5.0 s shaped (50, 3)")
    length = round(horizon_s / DT)
    if not 0 < horizon_s <= 5.0 or abs(length * DT - horizon_s) > 1e-8:
        raise ValueError("Use a positive 0.25 s multiple up to 5 s")
    reference_t = np.r_[0.0, (np.arange(50) + 1) * 0.1]
    reference_xy = np.vstack((np.zeros((1, 2)), native[:, :2]))
    reference_yaw = ego[2]
    c, s = np.cos(reference_yaw), np.sin(reference_yaw)
    global_xy = reference_xy @ np.array([[c, s], [-s, c]]) + ego[:2]
    current = np.asarray(ego, dtype=np.float64)
    controls = np.empty((length, 2))
    get_control = corrected_controller()
    for step in range(length):
        query = step * DT + (np.arange(8) + 1) * 0.5
        points = np.stack([np.interp(query, reference_t, global_xy[:, dim]) for dim in range(2)], axis=-1)
        c, s = np.cos(current[2]), np.sin(current[2])
        local = (points - current[:2]) @ np.array([[c, -s], [s, c]])
        right_forward = np.column_stack((-local[:, 1], local[:, 0]))
        controls[step] = get_control(right_forward, {"ego_velo": current[3], "ego_steer": current[4]})
        current = step_ego(current, controls[step])
    return controls


@lru_cache(maxsize=1)
def _upstream_densify():
    path = SOURCE / "sim/utils/sim_utils.py"
    definition, = [d for d in ast.parse(path.read_text()).body
                   if isinstance(d, ast.FunctionDef) and d.name == "dense_cam_poses"]
    scope = {"np": np, "SCR": SCR}
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(path), "exec"), scope)
    return scope["dense_cam_poses"]


@lru_cache(maxsize=8)
def ground_model(path):
    with Path(path).open("rb") as f:
        poses, height, commands = pickle.load(f)
    poses, commands = _upstream_densify()(poses, commands)
    return poses, height, commands


def ground_y(a, b, poses):
    index = np.argmin((poses[:, 0, 3] - a) ** 2 + (poses[:, 2, 3] - b) ** 2)
    c2w = poses[index]
    w2c = np.linalg.inv(c2w)
    xyz = w2c[:3, :3] @ np.array([a, 0, b]) + w2c[:3, 3]
    xyz[1] = 0
    return float((c2w[:3, :3] @ xyz + c2w[:3, 3])[1])


def actor_states(world, steps):
    """Return ConstantPlanner states in native scoring boxes at actual rendered steps."""
    steps = np.asarray(steps, dtype=np.int64)
    if steps.min() < 0:
        raise ValueError("Initial rendered frame is step 0")
    actors = []
    for actor in world["actors"]:
        if actor["planner"] != "ConstantPlanner" or world["yaml"]["load_HD_map"]:
            raise ValueError(f"World lacks exogenous ConstantPlanner traffic: {world['scenario']}")
        ground_poses, cam_height, _ = ground_model(world["ground_parameters"])
        a, b, h, yaw, v = np.asarray(actor["yaml_ab_height_yaw_speed"], dtype=np.float32)
        vx = np.float32(v * np.sin(yaw) * DT)
        vz = np.float32(v * np.cos(yaw) * DT)
        boxes = []
        for j in range(int(steps.max()) + 3):
            a, b = np.float32(a - vx), np.float32(b + vz)
            if j >= 1:
                height = np.float32(ground_y(float(a), float(b), ground_poses[:-1]) + cam_height + h)
                boxes.append([float(b), -float(a), -float(height), *actor["wlh_m"], float(yaw)])
        actors.append(np.asarray(boxes)[steps])
    return np.stack(actors, axis=1) if actors else np.empty((len(steps), 0, 7))


def signed_margin(ego, obstacle):
    """Separating-axis distance in meters; it is nonpositive when rectangles touch."""
    q = np.asarray(obstacle)
    a, b = ego[2], q[-1]
    u = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    v = np.array([[np.cos(b), np.sin(b)], [-np.sin(b), np.cos(b)]])
    axes = np.vstack([u, v])
    dx = q[:2] - ego[:2]
    a_proj = np.abs(axes @ u.T) @ np.array([EGO_LENGTH / 2, EGO_WIDTH / 2])
    b_proj = np.abs(axes @ v.T) @ np.array([q[4] / 2, q[3] / 2])
    return float(np.max(np.abs(axes @ dx) - a_proj - b_proj))


@lru_cache(maxsize=2)
def background_points(checkpoint):
    """Use the simulator's dynamic opacity and semantic mask from the frozen scene weights."""
    import torch

    torch.set_num_threads(1)
    state, _ = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    xyz, logits, opacity = state[1].detach().numpy(), state[4].detach().numpy(), state[7].detach().numpy()[:, 0]
    # Sigmoid is monotone; this computes the equivalent robust cutoff without exponentiation.
    visible = np.flatnonzero(opacity > np.log(4.0))
    cls = logits[visible].argmax(axis=-1)
    points = xyz[visible[(cls > 1) & (cls != 10)]]
    return points, cKDTree(points)


def background_contact(world, poses):
    points, tree = background_points(world["scene_model"])
    camera_poses, _, _ = ground_model(world["ground_parameters"])
    vr = np.radians(np.asarray(world["yaml"]["start_euler"], dtype=np.float64))
    flags = []
    for x, y, yaw, _, _ in poses:
        a, b = -y, x
        center = np.array([a, ground_y(a, b, camera_poses), b])
        vr[1] = -yaw
        rotate = SCR.from_euler("XYZ", vr).as_matrix()
        local = (points[tree.query_ball_point(center, 2.5, eps=0)] - center) @ rotate
        size = (np.abs(local[:, 0]) < EGO_WIDTH / 2) & (np.abs(local[:, 2]) < EGO_LENGTH / 2)
        hit = int((size & (local[:, 1] > 0) & (local[:, 1] < EGO_HEIGHT)).sum()) > 100
        flags.append(hit)
    return np.asarray(flags)


def evaluate_pair(pair_id, controls, ego=None, t0_s=0.0, *, root=OUT,
                  include_route=True, include_background=False):
    """Evaluate one explicit controls sequence in both frozen exogenous worlds.

    State is (x_forward_world_m, y_left_world_m, yaw_ccw_rad, speed_mps, steer_right_rad).
    Controls are (acc_mps2, steer_rate_right_radps) at 4 Hz.
    t0_s is relative to the rendered first frame, after the baseline runner's two resets.
    Returned trajectory is shared and untruncated; event progress is separately censored.
    """
    worlds, pairs = library(root)
    pair = pairs[pair_id]
    if (pair["classification"] != "empty_vs_single" or not pair["config_exact"]
            or pair["added_actor"]["planner"] != "ConstantPlanner"):
        raise ValueError("Expected a strict empty/ConstantPlanner pair")
    base, treated = [worlds[j] for j in pair["world_indices"]]
    if not np.array_equal(start_ego(base), start_ego(treated)):
        raise ValueError("Different initial ego state")
    step0 = round(t0_s / DT)
    if t0_s < 0 or abs(step0 * DT - t0_s) > 1e-8:
        raise ValueError("Start time must be a nonnegative multiple of 0.25 s")
    poses = rollout_ego(start_ego(base) if ego is None else ego, controls)
    timeline = t0_s + np.arange(len(poses)) * DT
    path = np.r_[0., np.cumsum(np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1))]
    longitudinal = (poses[:, :2] - poses[:1, :2]) @ np.array([np.cos(poses[0, 2]), np.sin(poses[0, 2])])
    route_distance, route_completion = None, None
    if include_route:
        route, _, _ = ground_model(base["ground_parameters"])
        qs = poses[:, :2]
        dist, index = cKDTree(np.column_stack((route[:, 2, 3], -route[:, 0, 3]))).query(qs)
        route_distance, route_completion = dist, (index + 1) / (len(route) * 0.9)
    bg = background_contact(base, poses) if include_background else None
    outcomes = []
    for world in (base, treated):
        objects = actor_states(world, np.arange(len(poses)) + step0)
        margins = np.array([min((signed_margin(q, obstacle) for obstacle in frame), default=np.inf)
                            for q, frame in zip(poses, objects, strict=True)])
        fg = margins <= 0
        hits = np.flatnonzero(fg)
        events = fg if bg is None else fg | bg
        if include_route:
            events = events | (route_distance > 10) | (route_completion >= 1)
        ends = np.flatnonzero(events)
        end = int(ends[0]) if len(ends) else len(poses) - 1
        outcomes.append({
            "scenario": world["scenario"], "foreground_clearance_m": margins,
            "minimum_foreground_clearance_m": float(margins.min()),
            "foreground_contact": fg, "first_foreground_contact_s": float(timeline[hits[0]]) if len(hits) else None,
            "actor_boxes": objects, "first_stop_s": float(timeline[end]) if len(ends) else None,
            "path_length_until_stop_m": float(path[end]), "longitudinal_until_stop_m": float(longitudinal[end]),
        })
    return {
        "pair_id": pair_id, "time_s": timeline, "ego": poses, "worlds": outcomes,
        "path_length_m": path, "longitudinal_displacement_m": longitudinal,
        "route_distance_m": route_distance, "route_completion_proxy": route_completion,
        "background_contact": bg,
    }


def parity(root=OUT, count=8):
    """Compare the first CPU update against recorded simulator states without reading metrics."""
    worlds, pairs = library(root)
    anchors = [pair for pair in pairs.values() if pair["classification"] == "empty_vs_single"
               and pair["config_exact"] and pair["added_actor"]["planner"] == "ConstantPlanner"]
    anchors = sorted(anchors, key=lambda pair: pair["pair_id"])[:count]
    results = []
    with np.load(Path(root) / "first_actions.npz", allow_pickle=False) as bank:
        order = {pair_id: i for i, pair_id in enumerate(bank["pair_id"])}
        for pair in anchors:
            for idx, world_id in enumerate(pair["world_indices"]):
                world = worlds[world_id]
                native = bank["native"][order[pair["pair_id"]], idx, 0, 1]
                ego = start_ego(world)
                u = controls_for_native(native, ego, horizon_s=DT)
                replay = evaluate_pair(pair["pair_id"], u, ego, root=root, include_route=False)
                slot = world["sample_slots"][0][1]
                with Path(slot["actor_pose_trace"]).open("rb") as f:
                    original = pickle.load(f)[0]["frames"][0]
                if original["time_stamp"] != DT:
                    raise ValueError("Baseline state is not the first executed step")
                actual = np.asarray(original["ego_box"])
                predicted = replay["ego"][1]
                ego_error = np.abs(actual[[0, 1, 6]] - predicted[:3])
                actor_actual = np.asarray(original["obj_boxes"], dtype=np.float64).reshape(-1, 7)
                actor_predicted = replay["worlds"][idx]["actor_boxes"][1]
                if not actor_actual.shape == actor_predicted.shape:
                    raise ValueError("Count of actor boxes differed")
                actor_error = np.abs(actor_actual - actor_predicted)
                angle_diff = actor_actual[:, 6] - actor_predicted[:, 6]
                actor_error[:, 6] = np.abs(np.arctan2(np.sin(angle_diff), np.cos(angle_diff)))
                results.append({
                    "pair_id": pair["pair_id"], "scenario": world["scenario"],
                    "ego_xyz_yaw_abs_delta": ego_error.tolist(),
                    "actor_box_max_abs_delta": actor_error.max(axis=0, initial=0).tolist(),
                    "first_control_acc_steer_rate": u[0].tolist(),
                })
    return {"observed_first_step_only": True, "records": results,
            "pass_ego_1cm_0p01rad": all(max(r["ego_xyz_yaw_abs_delta"]) < 0.01 for r in results),
            "pass_actor_1mm_0p001rad": all(max(r["actor_box_max_abs_delta"]) < 0.001 for r in results),
            "sources_sha256": {str(p): sha(p) for p in (ENVIRONMENT, ACTOR_CONTROLLER, KINEMATIC,
                                                       FROZEN / "hg_controller_diagnosis.py")}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=OUT)
    parser.add_argument("--parity-count", type=int, default=8)
    args = parser.parse_args()
    result = parity(args.library, args.parity_count)
    save_json(args.library / "physics-parity.json", result)
    print("parity", result["pass_ego_1cm_0p01rad"], result["pass_actor_1mm_0p001rad"], len(result["records"]))
