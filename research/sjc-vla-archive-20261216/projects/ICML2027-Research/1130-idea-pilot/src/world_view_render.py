"""Render native HUGSIM traffic interventions on one archived ego trajectory."""

import argparse
from contextlib import contextmanager
import fcntl
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
import os
from pathlib import Path
import shutil
from tempfile import mkdtemp
from time import perf_counter
from unittest.mock import patch
import zipfile

import numpy as np
from PIL import Image

from qwen_cohort import BATCH1, PILOT, digest, read, write_local
from world_view_inputs import CAMERAS, DT, HUG_SOURCE, ROOT, WORLDS
from world_view_inputs import background_key, is_constant_traffic, require, yaml_inputs


def array_sha(array):
    return sha256(np.ascontiguousarray(array)).hexdigest()


def restore_ego(env, state, steering):
    box = state["ego_box"]
    env.vab = np.asarray([-box[1], box[0]], dtype=np.float64)
    env.vr = env.start_vr.copy()
    env.vr[1] = -box[6]
    env.velo = state["ego_velo"]
    env.timestamp = state["timestamp"]
    env.last_accel = state["accelerate"]
    env.last_steer_rate = 0.0
    env.steer = steering
    require(np.max(np.abs(np.asarray(env.ego_box) - box)) < 1e-7, "Injected ego box differs from archived state")


def check_input(env, expected):
    info = env._get_info()
    require(info["timestamp"] == expected["timestamp"] and info["command"] == expected["command"]
            and info["ego_velo"] == expected["ego_velo"] and info["accelerate"] == expected["accelerate"],
            "Injected navigation, time, acceleration or speed changed")
    return info


def rigid_camera(env):
    front = env.cam_params["CAM_FRONT"]["v2c"]
    return {name: {"intrinsic": params["intrinsic"],
                   "c2w": (env.ego @ (front @ np.linalg.inv(params["v2c"]) @ env.cam_rect)).tolist()}
            for name, params in env.cam_params.items()}


def pixel_comparison(a, b):
    require(a.shape == b.shape and a.ndim == 3 and a.shape[-1] == 3 and a.dtype == b.dtype == np.uint8,
            "Unexpected exposure shape or dtype")
    diff = np.abs(a.astype(np.int16) - b.astype(np.int16))
    changed = np.any(diff, axis=2)
    ys, xs = np.where(changed)
    return {"left_sha256": array_sha(a), "right_sha256": array_sha(b), "pixels": int(changed.size),
            "changed_pixels": int(changed.sum()), "mean_absolute_channel_difference": float(diff.mean()),
            "largest_channel_difference": int(diff.max()),
            "bbox_xyxy_inclusive": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if len(xs) else None}


def dynamic_extent(env):
    actor, = env.render_kwargs["dynamic_gaussians"].values()
    local = actor.get_xyz.detach().cpu().numpy()
    visible = actor.get_opacity.detach().cpu().numpy().reshape(-1) > 1 / 255
    require(np.any(visible), "The native Gaussian actor has no visible support")
    lo, hi = np.quantile(local[visible], (0.001, 0.999), axis=0)
    return np.asarray(list(product(*zip(lo, hi, strict=True))))


def projected_actor_bbox(camera, transform, local_points):
    transform = np.asarray(transform)
    world = local_points @ transform[:3, :3].T + transform[:3, 3]
    view = np.column_stack((world, np.ones(len(world)))) @ np.linalg.inv(camera["c2w"]).T
    cfg = camera["intrinsic"]
    front = view[:, 2] > 0.05
    if not front.any():
        return None
    if not front.all():
        return [0, 0, cfg["W"], cfg["H"]]
    fx = cfg["W"] / (2 * np.tan(cfg["fovx"] / 2))
    fy = cfg["H"] / (2 * np.tan(cfg["fovy"] / 2))
    x = fx * view[:, 0] / view[:, 2] + cfg["cx"]
    y = fy * view[:, 1] / view[:, 2] + cfg["cy"]
    left, top = np.maximum(np.floor([x.min(), y.min()]) - 8, 0).astype(int)
    right, bottom = np.minimum(np.ceil([x.max(), y.max()]) + 8, [cfg["W"], cfg["H"]]).astype(int)
    return [int(left), int(top), int(right), int(bottom)] if left < right and top < bottom else None



def archive_rgb(archives, camera, step):
    timestamp = step * 250_000
    with Image.open(BytesIO(archives.read(f"{camera}/{timestamp}.png"))) as image:
        return np.asarray(image.convert("RGB"))


def timed_observation(env):
    import torch

    torch.cuda.synchronize()
    started = perf_counter()
    obs = env._get_obs()
    torch.cuda.synchronize()
    require(tuple(obs["rgb"]) == CAMERAS and all(np.any(frame) for frame in obs["rgb"].values()),
            "Unexpected physical camera set or empty exposure")
    return obs["rgb"], perf_counter() - started


def detect_collision(env):
    import torch
    from hugsim_env.envs.hug_sim import bg_collision_det, fg_collision_det

    verts = (env.ego[:3, :3] @ env.ego_verts.T).T + env.ego[:3, 3]
    foreground = fg_collision_det(env.ego_box, env.objs_list)
    background = bg_collision_det(env.points, torch.from_numpy(verts.astype(np.float32)).cuda())
    return bool(foreground), bool(background)


def traffic_snapshot(env):
    matrices = env.render_kwargs["planning"][0]
    return {key: matrix.detach().cpu().tolist() for key, matrix in matrices.items()}


def check_traffic(env, cpu_boxes):
    actual = np.asarray(env.objs_list)
    expected = np.asarray(cpu_boxes)
    require(actual.shape == expected.shape, "Selected traffic differs at the requested exposure clock")
    xy = np.max(np.abs(actual[:, :2] - expected[:, :2]))
    yaw = np.max(np.abs(np.angle(np.exp(1j * (actual[:, 6] - expected[:, 6])))))
    require(xy < 2e-4 and yaw < 1e-6 and np.array_equal(actual[:, 3:6], expected[:, 3:6]),
            f"Renderer state disagrees with verified ConstantPlanner replica (xy={xy}, yaw={yaw})")
    return actual.tolist()


@contextmanager
def temporary_world(env, planning):
    original = env.render_kwargs["planning"]
    env.render_kwargs["planning"] = planning
    try:
        yield
    finally:
        env.render_kwargs["planning"] = original


def start_environment(core, case, output):
    import gymnasium
    from hg_common import configuration
    from omegaconf import OmegaConf
    import random
    import torch

    clear = yaml_inputs(case["clear"])
    traffic = yaml_inputs(case["traffic"])
    require(not clear["plan_list"] and is_constant_traffic(traffic)
            and background_key(clear) == background_key(traffic), "Native YAMLs differ outside strict one-actor traffic")
    cfg = configuration(case["traffic"]["source"]["path"], front_only=False)
    require(cfg.kinematic.dt == DT and not cfg.scenario.load_HD_map, "Unexpected renderer configuration")
    cfg.camera.cams = OmegaConf.create({name: OmegaConf.to_container(cfg.camera.cams[name], resolve=True)
                                       for name in CAMERAS})
    seed = case["simulator_seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    started = perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    env = gymnasium.make("hugsim_env/HUGSim-v0", cfg=cfg, output=str(output))
    return env, perf_counter() - started, Path(cfg.model_path)


def replay_poses(env, case):
    states = case["ego_states_prefix"]
    restore_ego(env, states[0], 0)
    env.render_kwargs["planning"] = env.planner.plan_traj(0.0, env.ego_state)
    for k, state in enumerate(states):
        require(state["timestamp"] == k * DT, "Noncontiguous recorded poses")
        env.render_kwargs["planning"] = env.planner.plan_traj(k * DT, env.ego_state)
        restore_ego(env, state, case["steering"] if k == case["decision_step"] else 0.0)
        check_input(env, state)
        actor_boxes = check_traffic(env, case["traffic_boxes_prefix"][k])
        collision = detect_collision(env)
        require(not any(collision), f"Already contacting at input prefix step {k}: {collision}")
        rc, distance = env.route_completion
        require(rc < 1 and distance <= 10, f"Injected pose outside live route at step {k}")
        yield k, actor_boxes


def artifact_meta(identity, checksum=True):
    stat = identity.stat()
    return {"path": str(identity), "bytes": stat.st_size, "modified_ns": stat.st_mtime_ns,
            "sha256": digest(identity) if checksum else None}


def renderer_metadata(scene_folder, case, core):
    import importlib.metadata
    import sys
    import torch

    parts = [
        Path(__file__), Path(__file__).with_name("world_view_inputs.py"),
        Path(core.__file__), Path(core.simulator.__file__), HUG_SOURCE / "gaussian_renderer/__init__.py",
        HUG_SOURCE / "sim/hugsim_env/envs/hug_sim.py", HUG_SOURCE / "sim/utils/plan.py",
        HUG_SOURCE / "sim/utils/agent_controller.py", HUG_SOURCE / "configs/sim/kinematic.yaml",
        HUG_SOURCE / "configs/sim" / f"{case['clear']['dataset']}_camera.yaml",
        scene_folder / "cfg.yaml", scene_folder / "ground_param.pkl",
        BATCH1 / "code/hug_capture.py", core.INTEGRATION / "code/hugsim_actor.py",
        Path(__file__).with_name("world_pair_build.py"),
    ]
    ckpts = [scene_folder / "scene.pth", *(Path(p) / "gs.pth" for p in case["actor_assets"])]
    return {"python": sys.version.split()[0], "torch": str(torch.__version__), "cuda_abi": torch.version.cuda,
            "device": torch.cuda.get_device_name(0),
            "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "dependencies": {name: _version(importlib.metadata, name) for name in ("gsplat", "numpy", "gymnasium")},
            "renderer_sources": [artifact_meta(path) for path in parts],
            "checkpoint_assets": [artifact_meta(path, checksum=False) for path in ckpts],
            "static_scene": str(scene_folder), "geometry_backend": "HUGSIM native Gaussian renderer"}


def _version(metadata, name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def render_pair(core, case, output):
    import cv2
    import torch
    from world_pair_build import rgb_metrics, VISIBILITY_DELTA

    cv2.setNumThreads(1)
    torch.cuda.reset_peak_memory_stats()
    scratch = PILOT / "tmp/world-views/episodes" / case["id"]
    wrapper, init_seconds, model = start_environment(core, case, scratch)
    env = wrapper.unwrapped
    started = perf_counter()
    try:
        extent = dynamic_extent(env)
        exposures = []
        zip_path = output / "frames.zip"
        archived = Path(case["source"]["path"]) / "camera-frames.zip"
        with zipfile.ZipFile(zip_path, "x", compression=zipfile.ZIP_STORED) as target, \
                zipfile.ZipFile(archived) as source:
            for k, boxes in replay_poses(env, case):
                if k not in case["exposure_steps"]:
                    continue
                pose = env.ego.tolist()
                cameras = rigid_camera(env)
                native_actors = traffic_snapshot(env)
                traffic, traffic_time = timed_observation(env)
                with temporary_world(env, [{}, {}]):
                    require(not env.objs_list and env.ego.tolist() == pose and rigid_camera(env) == cameras,
                            "Camera rig or ego pose changed in clear render")
                    clear, clear_time = timed_observation(env)
                require(env.ego.tolist() == pose and rigid_camera(env) == cameras
                        and traffic_snapshot(env) == native_actors, "Between-render scene state changed")
                pairs = {}
                encode_started = perf_counter()
                for camera in CAMERAS:
                    expected = archive_rgb(source, camera, k)
                    paired = pixel_comparison(clear[camera], traffic[camera])
                    vision, support = rgb_metrics(clear[camera], traffic[camera])
                    actor_box = projected_actor_bbox(cameras[camera], next(iter(native_actors.values())), extent)
                    outside = support > VISIBILITY_DELTA
                    if actor_box is not None:
                        x0, y0, x1, y1 = actor_box
                        outside[y0:y1, x0:x1] = False
                    pairs[camera] = {"traffic_intervention": paired, "visible_support": vision,
                                     "actor_projected_bbox_xyxy": actor_box,
                                     "changed_gt2_pixels_outside_actor_box": int(outside.sum()),
                                     "clear_archive_parity": pixel_comparison(expected, clear[camera])}
                    for world, rgb in zip(WORLDS, (clear, traffic), strict=True):
                        encoded = BytesIO()
                        Image.fromarray(rgb[camera]).save(encoded, format="PNG", compress_level=1)
                        target.writestr(f"{world}/{camera}/{k * 250_000}.png", encoded.getvalue())
                exposures.append({"step": k, "time_us": k * 250_000, "cameras": cameras, "ego_se3": pose,
                                  "actor_se3": native_actors, "actor_boxes": boxes, "pixel_differences": pairs,
                                  "timing_s": {"clear_3_cameras": clear_time, "traffic_3_cameras": traffic_time,
                                               "png_encode_and_write": perf_counter() - encode_started}})
        require([entry["step"] for entry in exposures] == case["exposure_steps"], "Missing native exposure")
        visible = any(v["visible_support"]["visible_rgb_change"]
                      for v in exposures[-1]["pixel_differences"].values())
        exact = all(v["clear_archive_parity"]["changed_pixels"] == 0 for x in exposures
                    for v in x["pixel_differences"].values())
        return {"case_id": case["id"], "pair_id": case["pair_id"], "frames_sha256": digest(zip_path), "native_yaml_worlds": [
                    case["clear"]["source"], case["traffic"]["source"]],
                "manifest_reference": case["source"], "all_prefix_contacts_excluded": True,
                "exposures": exposures, "focal_traffic_visible": visible, "exact_clear_archive_parity": exact,
                "first_input_timing_us": case["decision_step"] * 250_000,
                "runtime": renderer_metadata(model, case, core), "setup_seconds": init_seconds,
                "render_and_verify_seconds": perf_counter() - started}
    finally:
        wrapper.close()
        import torch
        torch.cuda.empty_cache()


def configure(core, shard, profile="world-views"):
    scratch = PILOT / "tmp" / profile / f"runner-{shard:03d}"
    setup = core.simulator.simulator_environment
    with patch.object(core.simulator, "simulator_environment", lambda *_: setup(scratch)):
        core.configure()


def run_transplant(core, case, actions, output):
    from hg_controller_diagnosis import corrected_control
    from sim.utils.plan import planner

    render = read(output / "RENDER.json")
    require(actions["case_id"] == case["id"] and actions["pair_id"] == case["pair_id"]
            and actions["frames_sha256"] == render["frames_sha256"]
            and actions["render_receipt_sha256"] == digest(output / "RENDER.json"),
            "Actions refer to different native exposures")
    scratch = PILOT / "tmp/world-views/transplants" / case["id"]
    wrapper, init_seconds, _ = start_environment(core, case, scratch)
    env = wrapper.unwrapped
    try:
        for _ in replay_poses(env, case):
            pass
        scene_planner = env.planner
        scene_statistics = {key: value.clone() for key, value in scene_planner.stats.items()}
        scene_planning = env.render_kwargs["planning"]
        results = []
        for action in actions["actions"]:
            plan = np.asarray(action["control_plan_right_forward"], dtype=np.float64)
            require(plan.shape == (8, 2) and np.isfinite(plan).all(), "Invalid transplanted plan")
            focal = case["ego_states_prefix"][-1]
            restore_ego(env, focal, case["steering"])
            controller_started = perf_counter()
            acceleration, rate = map(float, corrected_control(plan, check_input(env, focal)))
            control_seconds = perf_counter() - controller_started
            controls = {"acc": acceleration, "steer_rate": rate}
            common_next_ego = None
            for world in WORLDS:
                restore_ego(env, focal, case["steering"])
                if world == "clear":
                    env.planner = planner([], ground=env.ground_model, dt=DT)
                    env.render_kwargs["planning"] = [{}, {}]
                else:
                    env.planner = scene_planner
                    env.planner.stats = {key: value.clone() for key, value in scene_statistics.items()}
                    env.render_kwargs["planning"] = scene_planning
                before = check_input(env, focal)
                started = perf_counter()
                _, reward, terminated, truncated, after = env.step(controls)
                require(after["timestamp"] == before["timestamp"] + DT, "Unexpected native physical clock")
                if common_next_ego is None:
                    common_next_ego = after["ego_box"]
                else:
                    require(common_next_ego == after["ego_box"], "One numeric command produced different ego motion")
                results.append({"from_world": action["world"], "to_world": world, "head": action["head"],
                                "mode": action["mode"], "seed": action["seed"], "controls": controls,
                                "anchor_ego": before["ego_box"], "next_ego": after["ego_box"],
                                "next_actor_boxes": after["obj_boxes"], "contact": bool(after["collision"]),
                                "route_completion": float(after["rc"]), "terminated": bool(terminated),
                                "truncated": bool(truncated), "reward": float(reward),
                                "elapsed_s": perf_counter() - started, "shared_controller_s": control_seconds})
        write_local(output / "TRANSPLANT.json", {"case_id": case["id"], "input_receipt_sha256": digest(output / "RENDER.json"),
                                                 "pair_id": case["pair_id"],
                                                 "setup_seconds": init_seconds, "physical_interval_seconds": DT,
                                                 "results": results})
    finally:
        wrapper.close()


def cases_for(manifest, requested, rank, shards):
    require(manifest.resolve().is_relative_to(ROOT), "World-view manifests must be inside the pilot")
    roster = read(manifest)["cases"]
    require(all(case["id"] and case["id"].replace("-", "").replace("_", "").isalnum() for case in roster),
            "Unsafe world-view case name")
    if requested:
        require(set(requested) <= {case["id"] for case in roster}, "Unknown world-view case")
        roster = [case for case in roster if case["id"] in requested]
    return roster[rank::shards]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("render", "transplant"))
    parser.add_argument("--manifest", type=Path, default=ROOT / "manifest.json")
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--rank", type=int, default=0)
    args = parser.parse_args()
    require(0 <= args.rank < args.shards, "Invalid renderer shard")
    require(os.environ.get("CUDA_VISIBLE_DEVICES"), "Bind one explicitly assigned visible GPU")
    cases = cases_for(args.manifest, args.cases, args.rank, args.shards)
    if not cases:
        return
    import qwen_hugsim as core

    configure(core, args.rank)
    rendered = ROOT / "rendered"
    rendered.mkdir(parents=True, exist_ok=True)
    for case in cases:
        final = rendered / case["id"]
        case_sha = sha256(json.dumps(case, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        with (rendered / f".{case['id']}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if args.command == "transplant":
                run_transplant(core, case, read(final / "ACTIONS.json"), final)
                continue
            if final.exists():
                receipt = read(final / "RENDER.json")
                require(receipt["case_id"] == case["id"] and receipt["case_sha256"] == case_sha
                        and receipt["frames_sha256"] == digest(final / "frames.zip"), "Changed existing render")
                continue
            staging = Path(mkdtemp(prefix=f".{case['id']}-", dir=rendered))
            try:
                receipt = render_pair(core, case, staging)
                receipt["case_sha256"] = case_sha
                write_local(staging / "RENDER.json", receipt)
                staging.replace(final)
                print(f"{case['id']}: native exposures={len(receipt['exposures'])}, "
                      f"clear_archive_exact={receipt['exact_clear_archive_parity']}, "
                      f"traffic_visible={receipt['focal_traffic_visible']}", flush=True)
            finally:
                if staging.exists():
                    shutil.rmtree(staging)


if __name__ == "__main__":
    main()
