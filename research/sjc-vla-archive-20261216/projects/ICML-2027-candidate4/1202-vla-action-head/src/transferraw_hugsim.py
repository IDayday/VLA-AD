"""Versioned HUGSIM protocol for the native IL and strict raw-1536 heads."""
import argparse
from collections import defaultdict
import fcntl
import hashlib
from importlib.metadata import distributions, version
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

import transfer_hugsim as legacy
from features_data import TASK, read_json
from features_native_il import PRIOR as PUBLIC_IL_RUNTIME
from features_online import MODEL_INFO, UPSTREAM as MODEL_SOURCE
from raw_vlm import VLM, VLM_SHA256
from transfer_contract import (
    CONTROLLERS, MODEL_SEED, PIN, PRIOR, SMOKE_SCENARIOS, UPSTREAM, audit_assets, cases,
    file_ref, renderer_paths, runtime_path, write_json,
)


PROTOCOL = "candidate4-hugsim-native-il-vs-strict-raw1536-v1"
ACTOR = Path(__file__).with_name("transferraw_actor.py")
REFERENCE_SHA = "3fb742a684e9886843822e129f1ca942bfe3daefac8966cbe31c1757275b373c"


class Actor(legacy.Actor):
    def __init__(self, root, label, model, rank):
        self.policy = label
        self.manifest = root / "protocol.json"
        private = root / f"worker-{rank:03d}" / label
        private.mkdir(exist_ok=True, parents=True)
        parent, child = socket.socketpair()
        self.pipe = Connection(parent.detach())
        cmd = [sys.executable, "-u", "-B", str(ACTOR), "--fd", str(child.fileno()),
               "--kind", model["kind"], "--scratch", str(private), "--feature-width", str(model["feature_width"])]
        if model["kind"] == "learned":
            cmd.extend(["--checkpoint", model["checkpoint"]["path"], "--policy-module", model["policy_module"]])
        try:
            with child, (private / f"actor-{uuid.uuid4().hex[:10]}.log").open("x") as log:
                self.process = subprocess.Popen(cmd, pass_fds=(child.fileno(),), stdout=log, stderr=subprocess.STDOUT)
            self.device = self.request("READY", timeout=420)
            if self.device["feature_width"] != model["feature_width"] or self.device["observation_placement"] != model["padding"]:
                raise ValueError("Live actor feature width or padding disagrees with the profile")
        except BaseException:
            self.close()
            raise


def runtime_profile():
    import torch

    cuda = torch.version.cuda or ""
    if sys.version_info[:2] != (3, 12) or cuda != "13.0":
        raise ValueError("The frozen final HUGSIM profile requires Python 3.12 and PPU CUDA SDK 13.0")
    paths, lib = renderer_paths(cuda)
    native = [paths["gsplat"] / "csrc.so", *paths["simple_knn"].glob("_C*.so")]
    if len(native) != 2:
        raise ValueError("Expected the pinned gsplat and simple_knn extensions")
    gym = next(distributions(name="gymnasium", path=[str(PRIOR / "runtime/site_v1")]))
    return {
        "name": "ppu-sdk13-frozen",
        "python": sys.version.split()[0],
        "torch": str(torch.__version__),
        "cuda": cuda,
        "dependencies": {**{package: version(package) for package in
                            ("transformers", "accelerate", "safetensors", "numpy", "Pillow")},
                         "gymnasium": gym.version},
        "renderer_binaries": [file_ref(path) for path in native],
        "libgl": str(lib),
    }


def extra_source_paths():
    local = Path(__file__).parent
    model_files = ("model/recogdrive_backbone.py", "model/recogdrive_agent.py", "model/recogdrive_diffusion_planner.py",
                   "model/utils/internvl_preprocess.py", "model/utils/conversation.py")
    return {
        Path(__file__), ACTOR, local / "transferraw_hugsim.sh",
        *(local / name for name in ("raw_vlm.py", "continuous_policy.py", "continuous.py",
                                    "action_head.py", "direct_actor.py", "features_data.py", "features_pack.py")),
        *(MODEL_SOURCE / name for name in model_files),
        *(VLM.glob("*.py")), VLM / "merges.txt",
        PUBLIC_IL_RUNTIME / "src/public_recog/infer.py",
        *UPSTREAM.glob("sim/hugsim_env/**/*.py"),
    }


def prepare(args):
    audit = audit_assets()
    audit["bound_sources"].extend(file_ref(path) for path in sorted(extra_source_paths()))
    model_info = read_json(MODEL_INFO)
    shared_vlm = model_info["VLM_files"]
    weights = file_ref(VLM / "model.safetensors")
    if (Path(model_info["VLM"]) != VLM or weights["sha256"] != VLM_SHA256
            or weights not in shared_vlm or any(file_ref(Path(item["path"])) != item for item in shared_vlm if item != weights)):
        raise ValueError("The two arms must use the same frozen public VLM and tokenizer")
    native = model_info["IL_checkpoint"]
    if file_ref(Path(native["path"])) != native:
        raise ValueError("The native IL checkpoint has changed")
    checkpoint = file_ref(args.checkpoint.resolve())
    if not args.smoke and checkpoint["sha256"] == REFERENCE_SHA:
        raise ValueError("The five-update checkpoint is exclusive to the connection gate")
    if args.smoke and checkpoint["sha256"] != REFERENCE_SHA:
        raise ValueError("The connection gate is frozen to the five-update reference checkpoint")
    models = {
        "native-il": {"kind": "native", "checkpoint": native, "input_tokens": 2800, "feature_width": 384,
                      "padding": "left", "action": "public FP32 expert and five-step DDIM"},
        "learned": {"kind": "learned", "representation": "strict-raw1536", "checkpoint": checkpoint, "input_tokens": 64,
                           "feature_width": args.feature_width, "padding": "right", "policy_module": args.policy_module,
                           "action": "direct single plan; final VLM states without the published IL projection"},
    }
    controllers = [controller for controller in CONTROLLERS if controller in args.controllers]
    noises = sorted(set(args.noises))
    scenarios = [row for row in cases() if not args.smoke or row["scenario_id"] in SMOKE_SCENARIOS]
    episodes = [{"scenario_id": row["scenario_id"], "scenario": row["source"], "dataset": row["dataset"],
                 "reconstruction": row["reconstruction"], "mode": row["mode"], "load_HD_map": row["load_HD_map"],
                 "noise": noise, "controller": controller, "arm": label}
                for row in scenarios for noise in noises for controller in controllers for label in models]
    profile = {
        "protocol_id": PROTOCOL,
        "source_audit": audit, "runtime_profile": runtime_profile(), "shared_public_vlm": shared_vlm,
        "hugsim_commit": PIN, "engineering": args.smoke, "max_steps": args.max_steps,
        "controllers": controllers, "noises": noises, "model_seed": MODEL_SEED, "models": models, "episodes": episodes,
        "primary_controller": "strict_upstream", "primary_noise": 0,
        "controls": "Published strict upstream primary; corrected_heading_v1 sensitivity",
        "association": "Both policies and all noise/controller variants of each scene are grouped on one GPU",
        "observation": "Current CAM_FRONT and four causal ego poses ending at current simulator timestamp",
        "action": "Ego rear axle [8,3], x forward, y left, yaw radians. HUGSIM control receives [-y,x].",
        "time": {"simulator_seconds": 0.25, "future_spacing_seconds": 0.5, "horizon_seconds": 4.0, "legacy_max_actions": 401},
        "main_metric": "Official episode hdscore on 0–1 scale",
    }
    output = args.root / "protocol.json"
    if output.exists():
        if profile != read_json(output):
            raise ValueError("The requested run differs from its frozen protocol")
    else:
        write_json(output, profile)
    print(f"Frozen {file_ref(output)['sha256']} for {len(episodes)} episodes", flush=True)


def get_protocol(root):
    protocol = read_json(root / "protocol.json")
    if protocol.get("protocol_id") != PROTOCOL:
        raise ValueError("Expected the versioned raw1536 protocol")
    return protocol


def guard_scores(*_args, **_kwargs):
    raise RuntimeError("Short engineering gates are barred from official HUGSIM scoring")


def worker(args):
    protocol = get_protocol(args.root)
    if protocol["engineering"]:
        environment = legacy.simulator_environment

        def engineering_environment(*positional):
            backend = environment(*positional)
            from sim.utils import score_calculator
            score_calculator.hugsim_evaluate = guard_scores
            return backend

        legacy.simulator_environment = engineering_environment
    legacy.Actor = Actor
    legacy.worker(args)


def collect(args):
    protocol = get_protocol(args.root)
    groups = defaultdict(list)
    seeds = {}
    for job in protocol["episodes"]:
        folder = legacy.episode_dir(args.root, job)
        row = read_json(folder / "accepted.json")
        if protocol["engineering"] and (row["official"] is not None or row["official_file"] is not None
                                        or row["status"] != "PASS_HUGSIM_SHORT_CLOSED_LOOP_ENGINEERING"
                                        or row["frames"] != protocol["max_steps"]):
            raise ValueError(f"Engineering episode unexpectedly finished or produced official scores: {folder}")
        trace = read_json(Path(row["trace"]["path"]))
        for step, decision in enumerate(trace):
            token = hashlib.sha256(f"{job['scenario_id']}|{step}".encode()).hexdigest()[:24]
            seed = int(hashlib.sha256(f"{token}|{MODEL_SEED}|{job['noise']}".encode()).hexdigest()[:8], 16)
            if decision["token"] != token or decision["seed"] != seed or decision["step"] != step:
                raise ValueError(f"Action RNG seed or trace order changed: {folder}")
            poses = np.asarray(decision["native_plan"])
            control = np.asarray(decision["control_waypoints"])
            if poses.shape != (8, 3) or not np.isfinite(poses).all():
                raise ValueError(f"Expected ego-frame poses in meters and radians: {folder}")
            np.testing.assert_array_equal(control, np.stack((-poses[:, 1], poses[:, 0]), axis=-1))
        first = trace[0]
        model = protocol["models"][job["arm"]]
        if first["feature_shape"] != [model["input_tokens"], model["feature_width"]] or first["padding"] != model["padding"]:
            raise ValueError("First feature or input layout mismatches the frozen protocol")
        fields = ("initial_rgb_sha256", "initial_rgb_shape", "initial_state_sha256", "initial_simulator_state_sha256",
                  "camera_tensor_sha256", "effective_prompt_sha256", "rope_positions_sha256", "visual_tiles",
                  "valid_tokens", "seed")
        initial = {key: first[key] for key in fields}
        expected_sim_seed = int(hashlib.sha256(f"HUGSIM_simulator|{job['scenario_id']}".encode()).hexdigest()[:8], 16)
        if row["simulator_seed"] != expected_sim_seed:
            raise ValueError("Simulator case seed differs from the frozen hash")
        initial["simulator_seed"] = expected_sim_seed
        initial["device"] = row["actor_device"]["visible"]
        groups[job["scenario_id"], job["controller"], job["noise"]].append(initial)
        seeds[job["scenario_id"], job["noise"]] = (initial["simulator_seed"], initial["seed"])
    for key, items in groups.items():
        if len(items) != len(protocol["models"]) or any(item != items[0] for item in items[1:]):
            raise ValueError(f"Paired first inputs, processed pixels, or seeds differ at {key}")
    noise_groups = defaultdict(list)
    for (scenario, _), (simulation, policy) in seeds.items():
        noise_groups[scenario].append((simulation, policy))
    for scenario, values in noise_groups.items():
        if len({simulation for simulation, _ in values}) != 1 or len({policy for _, policy in values}) != len(values):
            raise ValueError(f"Incorrect simulator versus policy seed pairing for {scenario}")
    check = {
        "protocol": file_ref(args.root / "protocol.json"), "engineering": protocol["engineering"],
        "paired_initials": len(groups), "episodes": len(protocol["episodes"]),
        "pairing": [
            {"scenario": key[0], "controller": key[1], "noise": key[2], **values[0]}
            for key, values in sorted(groups.items())
        ],
    }
    path = args.root / "paired-observations.json"
    if path.exists():
        if read_json(path) != check:
            raise ValueError("Paired observation receipt disagrees with replay")
    else:
        write_json(path, check)
    legacy.collect(args)


def launch(args):
    import torch

    protocol = get_protocol(args.root)
    allowed = 1 if protocol["engineering"] else 16
    physical = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = physical.split(",") if physical is not None else [str(i) for i in range(torch.cuda.device_count())]
    if len(devices) != args.gpus or len(set(devices)) != args.gpus or args.gpus != allowed:
        raise ValueError(f"This protocol requires {allowed} allocated devices, got {devices}")
    if torch.cuda.device_count() != args.gpus or any(torch.cuda.get_device_name(i) != "PPU-ZW810E" for i in range(args.gpus)):
        raise ValueError("Expected the frozen PPU-ZW810E device profile")
    if runtime_profile() != protocol["runtime_profile"]:
        raise ValueError("Renderer or runtime differs from the frozen protocol")
    legacy.verify_sources(protocol)
    for item in [*protocol["shared_public_vlm"], *(model["checkpoint"] for model in protocol["models"].values())]:
        if file_ref(Path(item["path"])) != item:
            raise ValueError(f"Frozen weights or tokenizer changed: {item['path']}")
    logs = args.root / f"launch-{uuid.uuid4().hex[:10]}"
    logs.mkdir(exist_ok=False)
    workers = []
    pending = [legacy.episode_dir(args.root, job) / "accepted.json" for job in protocol["episodes"]]
    total = len(pending)
    prior = -1
    start = monotonic()
    publish = None
    if os.getenv("COMPUTE_POOL_RUN_DIR"):
        sys.path.insert(0, str(TASK.parents[1] / "compute-pool"))
        from poollib.monitor import progress as publish
    try:
        for rank, device in enumerate(devices):
            cmd = [sys.executable, "-u", "-B", __file__, "worker", "--root", str(args.root),
                   "--rank", str(rank), "--world", str(args.gpus)]
            with (logs / f"rank-{rank:03d}.log").open("x") as log:
                workers.append(subprocess.Popen(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": device},
                                                stdout=log, stderr=subprocess.STDOUT))
        while True:
            codes = [proc.poll() for proc in workers]
            if any(code not in (0, None) for code in codes):
                raise RuntimeError(f"Unsuccessful HUGSIM workers {codes}; logs in {logs}")
            pending = [path for path in pending if not path.is_file()]
            done = total - len(pending)
            if done != prior:
                print(f"Completed {done}/{total} episodes", flush=True)
                prior = done
            if publish is not None:
                publish(done, total, "hugsim_strict_raw1536_episodes")
            if all(code == 0 for code in codes):
                break
            sleep(5)
        collect(args)
        print(f"Launch wall time {monotonic() - start:.1f} s", flush=True)
    finally:
        for proc in workers:
            if proc.poll() is None:
                proc.terminate()
        for proc in workers:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("prepare")
    setup.add_argument("--checkpoint", type=Path, required=True)
    setup.add_argument("--policy-module", required=True, choices=("continuous_policy",))
    setup.add_argument("--feature-width", type=int, required=True, choices=(1536,))
    setup.add_argument("--smoke", action="store_true")
    setup.add_argument("--max-steps", type=int)
    setup.add_argument("--noises", type=int, choices=(0, 1, 2), nargs="+", default=[0])
    setup.add_argument("--controllers", choices=CONTROLLERS, nargs="+", default=[CONTROLLERS[0]])
    run = commands.add_parser("worker")
    run.add_argument("--rank", type=int, required=True)
    run.add_argument("--world", type=int, choices=(1, 16), required=True)
    launcher = commands.add_parser("launch")
    launcher.add_argument("--gpus", choices=(1, 16), type=int, required=True)
    listing = commands.add_parser("collect")
    for command in (setup, run, launcher, listing):
        command.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    args.root = runtime_path(args.root)
    args.root.mkdir(exist_ok=True, parents=True)
    if args.command == "prepare" and (args.smoke != (args.max_steps is not None)
                                      or args.smoke and not 1 <= args.max_steps <= 8):
        parser.error("Engineering requires a bounded --max-steps of 1–8; full episodes use no override")
    if args.command == "worker" and not 0 <= args.rank < args.world:
        parser.error("Invalid worker rank")
    if args.command == "launch":
        with (args.root / ".launch.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            launch(args)
    else:
        {"prepare": prepare, "worker": worker, "collect": collect}[args.command](args)


if __name__ == "__main__":
    main()
