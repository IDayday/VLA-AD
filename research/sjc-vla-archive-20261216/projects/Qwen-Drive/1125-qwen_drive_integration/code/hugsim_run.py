"""Drive a compatible HUGSIM scenario with Qwen-Drive and save the official score."""

import argparse
import fcntl
from multiprocessing.connection import Connection
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys


TASK = Path(__file__).resolve().parents[1]
SHARED = Path(os.environ.get("QWEN_DRIVE_ALPAMAYO_ROOT", "/mnt/workspace/Alpamayo"))
BASELINE = SHARED / "1121-first-baselines"
HUG_CAMERAS = {
    "camera_front_wide_120fov": "CAM_FRONT",
    "camera_cross_left_120fov": "CAM_FRONT_LEFT",
    "camera_cross_right_120fov": "CAM_FRONT_RIGHT",
}


def main():
    sys.path.insert(0, str(BASELINE / "code/hugsim"))
    import simulator
    from common import CONTROLLERS, WORK, read
    from nav_endpoint import install

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("head", choices=("il", "rl"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--scenario", default="pandaset/scene-033-easy-00")
    parser.add_argument("--controller", choices=CONTROLLERS, default="corrected_heading_v1")
    parser.add_argument("--seed", type=int, default=20261125)
    args = parser.parse_args()

    population = {case["scenario_id"]: case for case in read(WORK / "population.json")}
    if args.scenario not in population:
        parser.error(f"Unknown compatible HUGSIM scenario: {args.scenario}")
    row = population[args.scenario]
    case = {
        "model": f"qwen-{args.head}", "controller": args.controller, "seed": args.seed,
        "scenario_id": args.scenario, "scenario": row["source"]["path"], "yaml_sha256": row["source"]["sha256"],
        **{key: row[key] for key in ("dataset", "reconstruction", "mode", "load_HD_map")},
    }

    class Actor(simulator.Actor):
        def __init__(self, head, log):
            parent, child = socket.socketpair()
            self.pipe = Connection(parent.detach())
            command = [TASK / "code/run_model.sh", TASK / "code/hugsim_actor.py", head, str(child.fileno())]
            try:
                with child, log.open("x") as output:
                    self.worker = subprocess.Popen(command, pass_fds=(child.fileno(),),
                                                   stdout=output, stderr=subprocess.STDOUT)
                self.device = self.receive("READY", 420)
            except BaseException:
                self.close()
                raise

    out = args.output.resolve()
    import torch

    native = TASK / "work/hugsim-sdk20/native"
    local_sdk = (torch.version.cuda or "").startswith("12.")
    if local_sdk and not (native / "gsplat/csrc.so").is_file():
        raise RuntimeError("Build HUGSIM's compatible extensions with code/build_hugsim_sdk20.sh")
    tcnn = TASK / "work/alpasim-sdk20/native"
    if local_sdk and not list((tcnn / "tinycudann_bindings").glob("*.so")):
        raise RuntimeError("Build tiny-cuda-nn with code/build_alpasim_sdk20.sh tcnn")
    out.mkdir(parents=True, exist_ok=False)
    signal.signal(signal.SIGTERM, simulator.stop)
    signal.signal(signal.SIGINT, simulator.stop)
    if local_sdk:
        runtime = out / "runtime"
        runtime.mkdir()
        for name in ("deps", "map_cache"):
            (runtime / name).symlink_to(simulator.RUNTIME / name, target_is_directory=True)
        packages = runtime / "native"
        packages.mkdir()
        for path in (native / "gsplat", native / "simple_knn", tcnn / "tinycudann", tcnn / "tinycudann_bindings"):
            (packages / path.name).symlink_to(path, target_is_directory=True)
        simulator.RUNTIME = runtime
    simulator.simulator_environment(out / "scratch")
    install()
    simulator.CAMERAS_BY_MODEL = {case["model"]: tuple(HUG_CAMERAS)}
    simulator.CAMERAS = HUG_CAMERAS
    simulator.policy_rgb = lambda obs, info, model: {cam: obs["rgb"][cam] for cam in HUG_CAMERAS.values()}
    episode = out / "episode"
    episode.mkdir()
    with (out / ".lock").open("x") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        actor = Actor(args.head, out / "actor.log")
        try:
            result = simulator.run_episode(actor, case, episode)
            print(result["scenario_id"], result["frames"], result["raw_official_scores"], flush=True)
        finally:
            actor.close()


if __name__ == "__main__":
    main()
