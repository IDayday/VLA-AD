"""Run the frozen HUGSIM controller, physics and official score with an Alpamayo actor."""

import argparse
import fcntl
import gc
import math
from multiprocessing.connection import Connection
import os
from pathlib import Path
import pickle
import random
import signal
import socket
import subprocess
import sys
from time import monotonic

from common import (
    CAMERAS, CAMERAS_BY_MODEL, CONTROLLERS, DATA, DRIVER_ENV, FROZEN, MODELS, SEEDS,
    PRIOR, PROJECT, RUNTIME, SOURCE, VENDOR, WORK, digest, read, seed, write,
)


def simulator_environment(scratch):
    app = {
        "XDG_CACHE_HOME": scratch / "xdg",
        "MPLCONFIGDIR": scratch / "matplotlib",
        "NUMBA_CACHE_DIR": scratch / "numba",
        "TORCH_EXTENSIONS_DIR": scratch / "torch-extensions",
        "TMPDIR": scratch / "tmp",
        "HUGSIM_OUTPUT_ROOT": scratch,
        "HUGSIM_NUSCENES_RAW": RUNTIME / "no_raw_nuscenes",
    }
    for key, folder in app.items():
        folder.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(folder)
    os.environ.update(HUGSIM_DATA_ROOT=str(DATA), HUGSIM_MAP_CACHE=str(RUNTIME / "map_cache"),
                      HUGSIM_LTF_SCRIPT="", HUGSIM_UNIAD_SCRIPT="", HUGSIM_VAD_SCRIPT="",
                      PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg", OMP_NUM_THREADS="1",
                      MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
                      TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1")
    sys.path[:0] = list(map(str, (RUNTIME / "deps", RUNTIME / "native", PRIOR / "runtime/site_v1",
                                SOURCE, SOURCE / "sim", VENDOR / "trajdata/src",
                                VENDOR / "nuscenes-devkit/python-sdk", FROZEN)))
    import tempfile
    import torch
    import trajdata
    from hg_common import install_camera_isolation

    tempfile.tempdir = os.environ["TMPDIR"]
    torch.set_num_threads(1)
    install_camera_isolation()
    unified_dataset = trajdata.UnifiedDataset

    def with_private_cache(*args, **kwargs):
        if kwargs.get("cache_location") != "~/.unified_data_cache":
            raise ValueError("Unexpected HUGSIM default map cache")
        kwargs.update(cache_location=str(RUNTIME / "map_cache"), num_workers=0)
        return unified_dataset(*args, **kwargs)

    trajdata.UnifiedDataset = with_private_cache


class Actor:
    def __init__(self, model, log):
        environment = {**os.environ, "PYTHONPATH": str(PROJECT / "public/tools" / (
            "alpamayo1-5" if model == "1.5" else "alpamayo2-edge") / "src"),
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}
        command = [DRIVER_ENV / "bin/python", "-B", Path(__file__).with_name("actor.py"), model]
        if model == "1.5":
            command.insert(0, PROJECT / "bin/with-team-weights-readonly")
        parent, child = socket.socketpair()
        self.pipe = Connection(parent.detach())
        try:
            with child, log.open("a") as output:
                self.worker = subprocess.Popen([*command, str(child.fileno())], env=environment,
                                               pass_fds=(child.fileno(),), stdout=output,
                                               stderr=subprocess.STDOUT)
            self.device = self.receive("READY", 420)
        except BaseException:
            self.close()
            raise

    def receive(self, expected, timeout):
        if not self.pipe.poll(timeout):
            raise TimeoutError(f"Timed out waiting for Alpamayo actor {expected}")
        response = self.pipe.recv()
        if response["status"] != expected:
            raise RuntimeError(response.get("error", response))
        return response

    def request(self, expected, *args):
        self.pipe.send((expected, *args))
        return self.receive(expected, 240)

    def close(self):
        try:
            if hasattr(self, "worker") and self.worker.poll() is None:
                try:
                    self.pipe.send(("QUIT",))
                    self.worker.wait(timeout=15)
                except (OSError, subprocess.TimeoutExpired):
                    self.worker.terminate()
                    try:
                        self.worker.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        self.worker.kill()
                        self.worker.wait()
        finally:
            self.pipe.close()


def policy_rgb(obs, info, model):
    import cv2

    raw = obs["rgb"]
    front = raw["CAM_FRONT"]
    height, width = front.shape[:2]
    intrinsic = info["cam_params"]["CAM_FRONT"]["intrinsic"]
    factor = math.tan(math.radians(15.0)) / math.tan(intrinsic["fovx"] / 2)
    crop_x, crop_y = round(width * factor), round(height * factor)
    start_x = round(intrinsic["cx"] - crop_x / 2)
    start_y = round(intrinsic["cy"] - crop_y / 2)
    if not (0 < crop_x <= width and 0 < crop_y <= height and 0 <= start_x <= width-crop_x
            and 0 <= start_y <= height-crop_y):
        raise ValueError("HUGSIM front camera cannot supply the calibrated 30-degree crop")
    views = {"FRONT_TELE": front[start_y:start_y + crop_y, start_x:start_x + crop_x]}
    views.update({name: raw[name] for name in raw})
    return {key: cv2.resize(views[key], (width, height), interpolation=cv2.INTER_LINEAR)
            if views[key].shape[:2] != (height, width) else views[key]
            for key in (CAMERAS[camera] for camera in CAMERAS_BY_MODEL[model])}


def run_episode(actor, case, directory):
    import gymnasium
    import hugsim_env  # registers the upstream environment
    import numpy as np
    import open3d as o3d
    import torch
    from omegaconf import OmegaConf
    from hg_common import configuration
    from hg_controller_diagnosis import corrected_control
    from sim.utils.sim_utils import traj2control, traj_transform_to_global
    from sim.utils.score_calculator import hugsim_evaluate

    scenario = Path(case["scenario"])
    if not scenario.resolve().is_relative_to(DATA / "scenarios/compatible") or digest(scenario) != case["yaml_sha256"]:
        raise ValueError(f"Wrong compatible scenario: {scenario}")
    scenario_id = case["scenario_id"]
    if f"{scenario.parent.name}/{scenario.stem}" != scenario_id:
        raise ValueError("Scenario identity and path disagree")
    controller = {"strict_upstream": traj2control, "corrected_heading_v1": corrected_control}[case["controller"]]
    cfg = configuration(scenario, front_only=False)
    physical_cameras = {CAMERAS[name] for name in CAMERAS_BY_MODEL[case["model"]]} - {"FRONT_TELE"}
    cfg.camera.cams = OmegaConf.create({name: OmegaConf.to_container(value, resolve=True)
                                       for name, value in cfg.camera.cams.items() if name in physical_cameras})
    if cfg.kinematic.dt != 0.25 or set(cfg.camera.cams) != physical_cameras:
        raise ValueError("Unexpected frozen simulator clock or camera rig")
    simulator_seed = seed(f"HUGSIM_simulator|{scenario_id}")
    random.seed(simulator_seed)
    np.random.seed(simulator_seed)
    torch.manual_seed(simulator_seed)
    torch.cuda.manual_seed_all(simulator_seed)
    env = gymnasium.make("hugsim_env/HUGSim-v0", cfg=cfg, output=str(directory))
    started = monotonic()
    data = {"type": "closeloop", "frames": []}
    decisions = []
    try:
        env.reset()
        obs, info = env.reset()
        session_seed = actor.request("BEGIN", case["seed"])["session_seed"]
        if session_seed != case["seed"]:
            raise ValueError("Actor seed does not match the frozen protocol")
        first_cameras = None
        terminated = truncated = False
        while not (terminated or truncated) and len(decisions) < 400:
            rgb = policy_rgb(obs, info, case["model"])
            if first_cameras is None:
                first_cameras = {k: {"shape": list(v.shape), "has_nonzero_rgb": bool(np.any(v))} for k, v in rgb.items()}
                if not first_cameras["CAM_FRONT"]["has_nonzero_rgb"]:
                    raise ValueError("HUGSIM returned an empty front camera")
            allowed = {key: info[key] for key in ("ego_box", "timestamp", "ego_velo", "accelerate", "command")}
            try:
                reply = actor.request("STEP", rgb, allowed)
            except RuntimeError as error:
                raise RuntimeError(f"{scenario_id} {case['controller']} seed {session_seed} "
                                   f"planning step {len(decisions)}: {error}") from error
            plan = np.asarray(reply["plan"])
            if plan.shape != (8, 2) or not np.isfinite(plan).all() or reply["inference_seed"] != session_seed + len(decisions):
                raise ValueError("Wrong model action shape or inference seed")
            acceleration, steer_rate = controller(plan, info)
            if not np.isfinite([acceleration, steer_rate]).all():
                raise ValueError("Controller returned a nonfinite action")
            obs, _, terminated, truncated, info = env.step(dict(acc=acceleration, steer_rate=steer_rate))
            local = plan[:, [1, 0]].copy()
            local[:, 1] *= -1
            absolute = traj_transform_to_global(local, info["ego_box"])
            data["frames"].append(dict(time_stamp=info["timestamp"], is_key_frame=True, ego_box=info["ego_box"],
                                       obj_boxes=info["obj_boxes"], obj_names=["car"] * len(info["obj_boxes"]),
                                       planned_traj=dict(traj=absolute, timestep=0.5), collision=info["collision"], rc=info["rc"]))
            decisions.append(dict(choice=reply["choice"], inference_seed=reply["inference_seed"],
                                  candidate_count=reply["candidate_count"],
                                  forced_candidates=reply["forced_candidates"],
                                  milliseconds=reply["milliseconds"]))
            if len(decisions) % 16 == 0 or terminated or truncated:
                write(directory / "LIVE.json", {"frames": len(decisions), "seconds": monotonic() - started,
                                                "route_completion": float(info["rc"]),
                                                "mean_actor_ms": float(np.mean([r["milliseconds"] for r in decisions]))})
        data_path = directory / "data.pkl"
        with data_path.open("wb") as file:
            pickle.dump([data], file, protocol=pickle.HIGHEST_PROTOCOL)
        ground = np.asarray(o3d.io.read_point_cloud(str(directory / "ground.ply")).points)
        scene = np.asarray(o3d.io.read_point_cloud(str(directory / "scene.ply")).points)
        scores = hugsim_evaluate([data], ground, scene)
        score_path = directory / "OFFICIAL_METRICS.json"
        write(score_path, scores)
        result = {**case, "status": "complete", "frames": len(decisions), "device": actor.device,
                  "simulator_seed": simulator_seed, "session_seed": session_seed, "first_cameras": first_cameras,
                  "raw_official_scores": {k: float(scores[k]) for k in ("hdscore", "pdms", "nc", "dac", "ttc", "c", "rc")},
                  "terminal": {"terminated": bool(terminated), "truncated": bool(truncated),
                               "collision": bool(info["collision"]), "route_completion": float(info["rc"])},
                  "episode_seconds": monotonic() - started, "decisions": decisions,
                  "data_sha256": digest(data_path), "official_metrics_sha256": digest(score_path)}
        write(directory / "COMPLETE.json", result)
        return result
    finally:
        env.close()
        del env
        gc.collect()
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rank", type=int, default=0)
    args = parser.parse_args()
    plan = read(args.plan)
    output = args.output.resolve()
    if not output.is_relative_to(WORK) or not args.plan.resolve().is_relative_to(WORK):
        raise ValueError("HUGSIM plans and output must be inside this task package")
    model = plan["model"]
    if model not in MODELS:
        raise ValueError(f"Unknown model {model}")
    cases = plan["cases"][args.rank::plan["ranks"]]
    if not cases:
        return
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    simulator_environment(output / f"rank-{args.rank:02}")
    if plan["phase"] == "repair" or model == "edge-single":
        from nav_endpoint import install

        install()
    actor = Actor(model, output / f"rank-{args.rank:02}-actor.log")
    write(output / f"rank-{args.rank:02}-device.json", actor.device)
    try:
        for case in cases:
            if case["model"] != model or case["controller"] not in CONTROLLERS or case["seed"] not in SEEDS:
                raise ValueError(f"Invalid HUGSIM case {case}")
            directory = output / "episodes" / case["controller"] / case["scenario_id"] / f"seed-{case['seed']}"
            directory.mkdir(parents=True, exist_ok=True)
            with (directory / ".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                final = directory / "COMPLETE.json"
                if final.is_file():
                    result = read(final)
                    if result["status"] != "complete" or any(result[k] != v for k, v in case.items()):
                        raise ValueError(f"Existing result does not match the planned case: {directory}")
                else:
                    result = run_episode(actor, case, directory)
                print(case["scenario_id"], case["controller"], case["seed"], result["frames"],
                      round(result["episode_seconds"], 2), result["raw_official_scores"]["hdscore"], flush=True)
    finally:
        actor.close()


def stop(signum, frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    main()
