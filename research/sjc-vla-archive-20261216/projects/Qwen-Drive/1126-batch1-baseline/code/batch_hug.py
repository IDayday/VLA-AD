"""Run the frozen heading-corrected HUGSIM simulator with a resident Qwen actor."""

import argparse
import json
from multiprocessing.connection import Connection
from pathlib import Path
import signal
import socket
import subprocess
import sys
import zipfile

from batch_contract import BASELINE, HEADS, INTEGRATION, RESOURCES, SEEDS, TASK, exclusive, read, sha256, write

HUG_CAMERAS = {
    "camera_front_wide_120fov": "CAM_FRONT",
    "camera_cross_left_120fov": "CAM_FRONT_LEFT",
    "camera_cross_right_120fov": "CAM_FRONT_RIGHT",
}


def configure(simulator, output):
    import torch
    native = INTEGRATION / "work/hugsim-sdk20/native"
    tcnn = INTEGRATION / "work/alpasim-sdk20/native"
    if (torch.version.cuda or "").startswith("12."):
        packages = output / "runtime/native"
        packages.mkdir(parents=True, exist_ok=True)
        links = {name: simulator.RUNTIME / name for name in ("deps", "map_cache")}
        for name, source in links.items():
            link = packages.parent / name
            if not link.is_symlink():
                link.symlink_to(source, target_is_directory=True)
        for path in (native / "gsplat", native / "simple_knn", tcnn / "tinycudann", tcnn / "tinycudann_bindings"):
            if not path.is_dir():
                raise FileNotFoundError(f"Missing SDK 2.0 HUGSIM extension {path}")
            link = packages / path.name
            if not link.is_symlink():
                link.symlink_to(path, target_is_directory=True)
        simulator.RUNTIME = packages.parent
    simulator.simulator_environment(output / "scratch")
    simulator.CAMERAS_BY_MODEL = {f"qwen-{head}": tuple(HUG_CAMERAS) for head in HEADS}
    simulator.CAMERAS = HUG_CAMERAS
    simulator.policy_rgb = lambda obs, info, model: {cam: obs["rgb"][cam] for cam in HUG_CAMERAS.values()}


def verify(episode, receipt):
    import numpy as np

    trace = episode / "inference.jsonl"
    frames = episode / "camera-frames.zip"
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    if len(rows) != receipt["frames"] or not rows:
        raise ValueError("HUGSIM inference row count differs from the simulator")
    with zipfile.ZipFile(frames) as archive:
        names = set(archive.namelist())
        if len(names) != len(rows) * len(HUG_CAMERAS):
            raise ValueError("HUGSIM camera stream is incomplete")
        for i, row in enumerate(rows):
            plan = np.asarray(row["native_trajectory"])
            target = plan[4:40:5, :2]
            plan_control = np.column_stack((-target[:, 1], target[:, 0]))
            if (row["decision_step"] != i or row["action_seed"] != receipt["seed"] + i or
                    not np.array_equal(plan_control, row["submitted_trajectory"]) or
                    not {name for sequence in row["input"]["camera_entries"].values() for name in sequence} <= names):
                raise ValueError(f"Missing exact HUGSIM input or submitted trajectory at {episode}/{i}")
    return {"inference_sha256": sha256(trace), "camera_sha256": sha256(frames), "decisions": len(rows)}


def run(args):
    sys.path.insert(0, str(BASELINE / "code/hugsim"))
    import simulator
    from nav_endpoint import install

    class Actor(simulator.Actor):
        def __init__(self, head, log):
            parent, child = socket.socketpair()
            self.pipe = Connection(parent.detach())
            command = [INTEGRATION / "code/run_model.sh", TASK / "code/hug_capture.py", head, str(child.fileno())]
            try:
                with child, log.open("x") as stream:
                    self.worker = subprocess.Popen(command, pass_fds=(child.fileno(),),
                                                   stdout=stream, stderr=subprocess.STDOUT)
                self.device = self.receive("READY", 420)
            except BaseException:
                self.close()
                raise

        def request(self, expected, *args):
            if expected == "BEGIN":
                args = (*args, self.scenario, str(self.episode))
            return super().request(expected, *args)

    population = {row["scenario_id"]: row for row in read(RESOURCES / "hugsim.json")}
    requests = read(args.cases)
    keys = {(case["scenario_id"], case["seed"]) for case in requests}
    if not keys or len(requests) != len(keys) or any(scene not in population or seed not in SEEDS for scene, seed in keys):
        raise ValueError("Invalid HUGSIM cases")
    output = args.output.resolve()
    with exclusive(output / ".lock"):
        signal.signal(signal.SIGTERM, simulator.stop)
        signal.signal(signal.SIGINT, simulator.stop)
        configure(simulator, output)
        install()
        actor = None
        receipts = []
        try:
            for i, request in enumerate(requests):
                scenario, seed = request["scenario_id"], request["seed"]
                row = population[scenario]
                case = {"model": f"qwen-{args.head}", "controller": "corrected_heading_v1", "seed": seed,
                        "scenario_id": scenario, "scenario": row["source"]["path"], "yaml_sha256": row["source"]["sha256"],
                        **{key: row[key] for key in ("dataset", "reconstruction", "mode", "load_HD_map")}}
                root = output / "episodes" / scenario / str(seed)
                target = root / "ACCEPTED.json"
                if target.exists():
                    receipt = read(target)
                    if receipt["case"] != case:
                        raise ValueError(f"HUGSIM receipt identity changed at {root}")
                else:
                    if actor is None:
                        logs = output / "actor-logs"
                        logs.mkdir(exist_ok=True)
                        number = sum(1 for _ in logs.iterdir())
                        actor = Actor(args.head, logs / f"{number:04}.log")
                    attempt = root / f"attempt-{len(list(root.glob('attempt-*'))):03}"
                    attempt.mkdir(parents=True)
                    actor.scenario, actor.episode = scenario, attempt
                    result = simulator.run_episode(actor, case, attempt)
                    actor.request("END")
                    receipt = {"case": case, "episode": str(attempt), "score": result["raw_official_scores"],
                               "evidence": verify(attempt, result)}
                    write(target, receipt)
                receipts.append(receipt)
                print(scenario, seed, i + 1, len(requests), receipt["score"], flush=True)
        finally:
            if actor is not None:
                actor.close()
        write(output / "acceptance.json", {"model": args.head, "evidence": receipts,
              "assigned": len(requests), "complete": len(receipts) == len(requests)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("head", choices=HEADS)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cases", type=Path, required=True)
    run(parser.parse_args())
