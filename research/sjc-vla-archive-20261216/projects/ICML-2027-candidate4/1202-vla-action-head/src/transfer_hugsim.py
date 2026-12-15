"""Prepare, launch and verify paired HUGSIM closed-loop transfer runs."""
import argparse
from collections import defaultdict
import fcntl
import hashlib
import json
from multiprocessing.connection import Connection
import os
from pathlib import Path
import socket
import subprocess
import sys
from time import monotonic, sleep
import uuid

import numpy as np

from features_data import TASK, read_json
from features_online import MODEL_INFO, UPSTREAM as RECOG_MODEL_SOURCE, prompt_and_aux
from transfer_contract import (
    CONTROLLERS, FROZEN, MODEL_SEED, PIN, SMOKE_SCENARIOS, STATE_KEYS,
    audit_assets, cases, file_ref, runtime_path, simulator_environment, write_json,
)

from transfer_summary import summarize


ACTOR_SCRIPT = Path(__file__).with_name("transfer_actor.py")
SCORE_KEYS = ("hdscore", "pdms", "nc", "dac", "ttc", "c", "rc")


class Actor:
    def __init__(self, root, label, model, rank):
        self.policy = label
        self.manifest = root / "protocol.json"
        private = root / f"worker-{rank:03d}" / label
        private.mkdir(exist_ok=True, parents=True)
        parent, child = socket.socketpair()
        self.pipe = Connection(parent.detach())
        cmd = [sys.executable, "-u", "-B", str(ACTOR_SCRIPT), "--fd", str(child.fileno()),
               "--kind", model["kind"], "--scratch", str(private)]
        if model["kind"] == "learned":
            cmd.extend(["--checkpoint", model["checkpoint"]["path"]])
        try:
            with child, (private / f"actor-{uuid.uuid4().hex[:10]}.log").open("x") as log:
                self.process = subprocess.Popen(cmd, pass_fds=(child.fileno(),), stdout=log, stderr=subprocess.STDOUT)
            self.device = self.request("READY", timeout=420)
        except BaseException:
            self.close()
            raise

    def request(self, status, *args, timeout=120):
        if status != "READY":
            self.pipe.send((status, *args))
        if not self.pipe.poll(timeout):
            raise TimeoutError(f"HUGSIM actor {self.policy} timed out waiting for {status}")
        reply = self.pipe.recv()
        if reply["status"] != status:
            raise RuntimeError(reply.get("error", reply))
        return reply

    def begin(self, scenario, noise):
        self.steps = []
        self.request("BEGIN", scenario, noise)

    def step(self, obs, info, step):
        allowed = {key: info[key] for key in STATE_KEYS}
        reply = self.request("STEP", obs["rgb"]["CAM_FRONT"], allowed, step)
        raw = np.asarray(reply["native_plan"])
        lidar = np.asarray(reply["plan"])
        np.testing.assert_array_equal(lidar, np.stack((-raw[:, 1], raw[:, 0]), axis=-1))
        self.steps.append({"step": step, **{key: value for key, value in reply.items() if key not in ("plan", "status")}})
        return reply

    def close(self):
        try:
            if getattr(self, "process", None) is not None and self.process.poll() is None:
                try:
                    self.pipe.send(("QUIT",))
                    self.process.wait(timeout=15)
                except (OSError, subprocess.TimeoutExpired):
                    self.process.terminate()
                    try:
                        self.process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        self.process.kill()
                        self.process.wait()
        finally:
            self.pipe.close()


def prepare(args):
    audit = audit_assets()
    rows = cases()
    chosen = set(SMOKE_SCENARIOS if args.smoke else [row["scenario_id"] for row in rows])
    scenarios = [row for row in rows if row["scenario_id"] in chosen]
    if {row["scenario_id"] for row in scenarios} != chosen:
        raise ValueError("Expected frozen scenario IDs")
    native = read_json(MODEL_INFO)["IL_checkpoint"]
    if file_ref(Path(native["path"])) != native:
        raise ValueError("Published IL checkpoint does not match its frozen manifest")
    models = {"native-il": {"kind": "native", "checkpoint": native, "input_tokens": 2800}}
    if args.checkpoint:
        checkpoint = args.checkpoint.resolve()
        models["learned"] = {"kind": "learned", "checkpoint": file_ref(checkpoint), "input_tokens": 64}
        audit["bound_sources"].append(file_ref(TASK / "src/policy.py"))
    elif not args.smoke:
        raise ValueError("A full paired protocol requires the frozen learned checkpoint")
    controllers = tuple(controller for controller in CONTROLLERS if controller in args.controllers)
    noises = sorted(set(args.noises))
    episodes = [{"scenario_id": row["scenario_id"], "scenario": row["source"], "dataset": row["dataset"],
                 "reconstruction": row["reconstruction"], "mode": row["mode"], "load_HD_map": row["load_HD_map"],
                 "noise": noise, "controller": controller, "arm": label}
                for row in scenarios for noise in noises for controller in controllers for label in models]
    protocol = {
        "source_audit": audit, "hugsim_commit": PIN, "engineering": args.smoke, "max_steps": args.max_steps,
        "controllers": controllers, "noises": noises, "model_seed": MODEL_SEED, "models": models, "episodes": episodes,
        "simulator_clock_seconds": 0.25, "planner_clock_seconds": 0.5, "path_horizon_seconds": 4.0,
        "legacy_loop_max_actions": 401,
        "observation": "Current CAM_FRONT and four causal ego poses ending at the current state",
        "action": "Ego rear axle (forward, left, heading radians) to HUGSIM (right = -left, forward)",
        "main_metric": "Official episode hdscore on 0–1 scale",
    }
    protocol = json.loads(json.dumps(protocol))
    output = args.root / "protocol.json"
    if output.exists():
        if read_json(output) != protocol:
            raise ValueError("Protocol already frozen with a different recipe")
    else:
        write_json(output, protocol)
    print(f"Frozen {len(scenarios)} configurations × {len(models)} policies × {len(controllers)} controllers "
          f"× {len(noises)} noise indices = {len(episodes)} episodes", flush=True)


def episode_dir(root, job):
    return root / "receipts" / job["controller"] / job["arm"] / job["scenario_id"] / f"S{job['noise']}"


def verify_sources(protocol):
    for item in protocol["source_audit"]["bound_sources"]:
        if file_ref(Path(item["path"])) != item:
            raise ValueError(f"Frozen protocol source changed: {item['path']}")


def worker(args):
    protocol = read_json(args.root / "protocol.json")
    scenarios = sorted({job["scenario_id"] for job in protocol["episodes"]})
    owned = set(scenarios[args.rank::args.world])
    jobs = [job for job in protocol["episodes"] if job["scenario_id"] in owned]
    jobs.sort(key=lambda job: (job["arm"] != "native-il", job["controller"], job["noise"], job["scenario_id"]))
    if not jobs:
        return
    import torch

    if torch.cuda.device_count() != 1:
        raise ValueError("Each worker must see one allocated CUDA device")
    torch.cuda.set_device(0)
    backend = simulator_environment(args.root, args.rank, any(job["load_HD_map"] for job in protocol["episodes"]))
    import hg_common
    import hg_loop

    actors = {}
    try:
        for job in jobs:
            folder = episode_dir(args.root, job)
            folder.mkdir(parents=True, exist_ok=True)
            with (folder / ".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                target = folder / "accepted.json"
                if target.is_file():
                    if read_json(target)["job"] != job:
                        raise ValueError(f"Existing receipt disagrees with {job['scenario_id']}")
                    continue
                if file_ref(Path(job["scenario"]["path"])) != job["scenario"]:
                    raise ValueError(f"Scenario YAML changed at {job['scenario_id']}")
                label = job["arm"]
                if label not in actors:
                    # Keep a single VLM resident per card on the current policy arm.
                    for actor in actors.values():
                        actor.close()
                    actors = {label: Actor(args.root, label, protocol["models"][label], args.rank)}
                actor = actors[label]
                attempt = folder / f"attempt-{uuid.uuid4().hex[:10]}"
                attempt.mkdir(exist_ok=False)
                hg_common.ROOT = hg_loop.ROOT = attempt
                result = hg_loop.episode(
                    actor, job["scenario"]["path"], job["noise"], scope="current",
                    max_steps=protocol["max_steps"], controller_mode=job["controller"],
                )
                if result["frames"] != len(actor.steps) or not actor.steps:
                    raise ValueError("Closed-loop actor trace and simulator frame count differ")
                if not protocol["engineering"] and result["status"] != "COMPLETE_REAL_HUGSIM_FROZEN_POLICY_EPISODE":
                    raise ValueError("Expected an official complete episode")
                trace = attempt / "action-trace.json"
                write_json(trace, actor.steps)
                metric = result.get("raw_official_scores")
                if metric is not None and (set(metric) != set(SCORE_KEYS) or not np.isfinite(list(metric.values())).all()):
                    raise ValueError("Invalid official HUGSIM metrics")
                evidence = {
                    "job": job, "status": result["status"], "attempt": str(attempt),
                    "official": metric, "engineer": protocol["engineering"],
                    "frames": result["frames"], "actor_device": actor.device, "renderer": backend,
                    "trace": file_ref(trace), "data": result.get("data"),
                    "official_file": result.get("official_metrics"),
                    "initial_rgb_sha256": actor.steps[0]["initial_rgb_sha256"],
                    "initial_state_sha256": actor.steps[0]["initial_state_sha256"],
                    "initial_rgb_shape": actor.steps[0]["initial_rgb_shape"],
                    "first_policy_seed": actor.steps[0]["seed"],
                    "simulator_seed": int(hashlib.sha256(f"HUGSIM_simulator|{job['scenario_id']}".encode()).hexdigest()[:8], 16),
                    "episode_seconds": result.get("episode_seconds"),
                }
                write_json(target, evidence)
                print(job["arm"], job["controller"], job["scenario_id"], job["noise"], result["frames"],
                      result["status"], flush=True)
    finally:
        for actor in actors.values():
            actor.close()


def collect(args):
    protocol = read_json(args.root / "protocol.json")
    paired = defaultdict(list)
    stats = defaultdict(list)
    accepted = []
    missing = []
    for job in protocol["episodes"]:
        path = episode_dir(args.root, job) / "accepted.json"
        if not path.exists():
            missing.append(job)
            continue
        row = read_json(path)
        if row["job"] != job or row["trace"] != file_ref(Path(row["trace"]["path"])):
            raise ValueError(f"Invalid completed episode {path}")
        if not protocol["engineering"]:
            for key in ("data", "official_file"):
                if row[key] != file_ref(Path(row[key]["path"])):
                    raise ValueError(f"Missing official artifact {row[key]}")
            stats[job["controller"], job["arm"], job["noise"]].append(row)
            accepted.append(row)
        paired[job["scenario_id"], job["controller"], job["noise"]].append(row)
    if missing:
        raise ValueError(f"Only {len(protocol['episodes']) - len(missing)}/{len(protocol['episodes'])} episodes complete")
    for key, comparison in paired.items():
        signature = ("initial_rgb_sha256", "initial_state_sha256", "simulator_seed", "first_policy_seed")
        if len(comparison) != len(protocol["models"]) or any(len({row[field] for row in comparison}) != 1 for field in signature):
            raise ValueError(f"Paired initial observations or seeds differ for {key}")
    summaries = [
        {"controller": key[0], "arm": key[1], "noise": key[2], "episodes": len(rows),
         "reconstructions": len({row["job"]["reconstruction"] for row in rows}),
         **{metric: float(np.mean([row["official"][metric] for row in rows])) for metric in SCORE_KEYS},
         "median_seconds": float(np.median([row["episode_seconds"] for row in rows]))}
        for key, rows in sorted(stats.items())
    ]
    out = {"engineering": protocol["engineering"], "complete_episodes": len(protocol["episodes"]),
           "paired_initial_states_verified": len(paired), "per_seed_summaries": summaries,
           "protocol_summaries": summarize(accepted, protocol["models"]) if accepted else []}
    summary = args.root / "summary.json"
    if summary.exists():
        if read_json(summary) != out:
            raise ValueError("Summary differs from the completed episode receipts")
    else:
        write_json(summary, out)
    print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)


def launch(args):
    import torch

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    roster = visible.split(",") if visible is not None else [str(i) for i in range(torch.cuda.device_count())]
    if len(roster) != args.gpus or len(set(roster)) != len(roster):
        raise ValueError(f"Expected {args.gpus} allocated devices, found {roster}")
    protocol = read_json(args.root / "protocol.json")
    if args.gpus == 1 and not protocol["engineering"]:
        raise ValueError("Formal HUGSIM runs require a 16-device launch")
    verify_sources(protocol)
    for model in protocol["models"].values():
        if file_ref(Path(model["checkpoint"]["path"])) != model["checkpoint"]:
            raise ValueError("Policy checkpoint changed after protocol freeze")
    logs = args.root / f"launch-{uuid.uuid4().hex[:10]}"
    logs.mkdir(exist_ok=False)
    processes = []
    start = monotonic()
    publish = None
    if os.getenv("COMPUTE_POOL_RUN_DIR"):
        sys.path.insert(0, str(TASK.parents[1] / "compute-pool"))
        from poollib.monitor import progress as publish
    pending = [episode_dir(args.root, job) / "accepted.json" for job in protocol["episodes"]]
    last_count = -1
    try:
        for rank, device in enumerate(roster):
            command = [sys.executable, "-u", "-B", __file__, "worker", "--root", str(args.root),
                       "--rank", str(rank), "--world", str(len(roster))]
            with (logs / f"rank-{rank:03d}.log").open("x") as log:
                processes.append(subprocess.Popen(command, env={**os.environ, "CUDA_VISIBLE_DEVICES": device},
                                                  stdout=log, stderr=subprocess.STDOUT))
        while True:
            codes = [proc.poll() for proc in processes]
            if any(code not in (0, None) for code in codes):
                raise RuntimeError(f"HUGSIM workers failed {codes}; see {logs}")
            pending = [path for path in pending if not path.is_file()]
            count = len(protocol["episodes"]) - len(pending)
            if count != last_count:
                print(f"Completed {count}/{len(protocol['episodes'])} episodes", flush=True)
                last_count = count
            if publish is not None:
                publish(count, len(protocol["episodes"]), "hugsim_transfer_episodes")
            if all(code == 0 for code in codes):
                break
            sleep(10)
        collect(args)
        print(f"Launch wall time {monotonic() - start:.1f} seconds", flush=True)
    finally:
        for proc in processes:
            if proc.poll() is None:
                proc.terminate()
        for proc in processes:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def cpu_gates(args):
    """Exercise runtime import/GL binding, the real controllers and historical observations without GPU work."""
    import torch

    audit = audit_assets()
    backend = simulator_environment(args.root, 0, False)
    import gymnasium
    import hugsim_env
    import open3d
    from simple_knn._C import distCUDA2
    from gsplat import csrc, rasterization
    from hg_common import configuration
    from hg_observations import ObservationHistory, coordinate_checks, to_lidar
    from hg_controller_diagnosis import corrected_control
    from sim.utils.sim_utils import traj2control, traj_transform_to_global

    test_info = {"ego_velo": 1., "ego_steer": 0.}
    results = []
    for curve in (0., -.02, .02):
        times = np.arange(1, 9) * .5
        native = np.stack((times, -curve * times**2, np.zeros(8)), axis=-1)
        lidar = to_lidar(native)
        old = np.asarray(traj2control(lidar, test_info))
        new = np.asarray(corrected_control(lidar, test_info))
        results.append({"curve": curve, "strict": old.tolist(), "corrected": new.tolist()})
    if not (abs(results[0]["corrected"][1]) < 1e-8 and abs(results[0]["strict"][1]) >= .39
            and results[1]["corrected"][1] < 0 < results[2]["corrected"][1]):
        raise ValueError("Controller signs or established straight-line behavior changed")
    position = np.asarray(traj_transform_to_global([[1, 0], [2, 0]], [10, 20, 0, 1, 2, 3, np.pi / 2]))
    np.testing.assert_allclose(position, [[10, 21, np.pi / 2]], atol=1e-12)
    chronology = coordinate_checks()
    rgb = np.ones((32, 48, 3), dtype=np.uint8)
    history = ObservationHistory("fixed-cpu-exercise")
    observations = []
    for step in range(9):
        info = {"timestamp": step * .25, "ego_velo": 2., "accelerate": .4, "ego_steer": .09,
                "ego_box": [step * .5, 0., 0., 2., 4., 1.5, 0.], "command": 2}
        payload = history.payload({"rgb": {"CAM_FRONT": rgb}}, info, step)
        _, aux = prompt_and_aux(payload["case"])
        observations.append(aux)
    np.testing.assert_allclose(observations[-1][:12].reshape(4, 3)[:, 0], [-3, -2, -1, 0])
    np.testing.assert_array_equal(observations[-1][20:], [0, 1, 0, 0])
    sys.path.insert(0, str(RECOG_MODEL_SOURCE))
    from model.utils.internvl_preprocess import load_image

    checked = []
    for row in cases():
        if row["scenario_id"] not in SMOKE_SCENARIOS:
            continue
        cfg = configuration(row["source"]["path"], front_only=True)
        if cfg.kinematic.dt != .25 or list(cfg.camera.cams) != ["CAM_FRONT"]:
            raise ValueError("Pinned camera/clock configuration changed")
        intrinsics = cfg.camera.cams.CAM_FRONT.intrinsics
        shape = [intrinsics.H, intrinsics.W, 3]
        pixels = load_image(np.zeros(shape, dtype=np.uint8), max_num=12)
        checked.append({"scenario": row["scenario_id"], "shape": shape, "tiles": len(pixels),
                        "map": row["load_HD_map"], "model_path": cfg.model_path})
    out = {**audit, "backend": backend, "open3d": open3d.__version__, "gymnasium": gymnasium.__version__,
           "native_imports": [distCUDA2.__module__, rasterization.__module__, csrc.__name__],
           "camera_configs": checked,
           "controller_checks": results, "history_checks": chronology,
           "native_extensions_exercised_on_device": False,
           "local_pose_to_world_checked_with_pi_over_2": True, "torch": str(torch.__version__)}
    write_json(args.root / "cpu-gates.json", out)
    print(json.dumps({key: value for key, value in out.items() if key != "bound_sources"}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("prepare")
    setup.add_argument("--checkpoint", type=Path)
    setup.add_argument("--smoke", action="store_true")
    setup.add_argument("--max-steps", type=int)
    setup.add_argument("--noises", type=int, choices=range(5), nargs="+", default=[0])
    setup.add_argument("--controllers", choices=CONTROLLERS, nargs="+", default=list(CONTROLLERS))
    worker_parser = commands.add_parser("worker")
    worker_parser.add_argument("--rank", type=int, required=True)
    worker_parser.add_argument("--world", type=int, required=True)
    launcher = commands.add_parser("launch")
    launcher.add_argument("--gpus", choices=(1, 16), type=int, required=True)
    audit = commands.add_parser("cpu-gates")
    gather = commands.add_parser("collect")
    for entry in (setup, worker_parser, launcher, audit, gather):
        entry.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    args.root = runtime_path(args.root)
    args.root.mkdir(exist_ok=True, parents=True)
    if args.command == "prepare" and args.max_steps is not None and (not args.smoke or args.max_steps <= 0):
        parser.error("--max-steps requires a positive bound on an engineering run")
    if args.command == "worker" and not 0 <= args.rank < args.world:
        parser.error("Invalid worker rank")
    if args.command == "launch":
        with (args.root / ".launch.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            launch(args)
        return
    {"prepare": prepare, "worker": worker, "cpu-gates": cpu_gates, "collect": collect}[args.command](args)


if __name__ == "__main__":
    main()
