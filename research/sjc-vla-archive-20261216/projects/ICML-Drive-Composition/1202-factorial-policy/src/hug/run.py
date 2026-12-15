"""Run a predeclared 2x2 closed-loop panel with one resident dual-head actor per GPU."""
import argparse
from collections import defaultdict
import fcntl
import hashlib
import json
from multiprocessing.connection import Connection
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
from uuid import uuid4

import numpy as np

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]
LOGS = TASK / "logs/hug"
QWEN = Path("/mnt/workspace/Qwen-Drive")
INTEGRATION = QWEN / "1125-qwen_drive_integration"
BASE = QWEN / "1126-batch1-baseline"
ALPA = Path("/mnt/workspace/Alpamayo/1121-first-baselines")
sys.path[:0] = [str(HERE.parent), str(BASE / "code"), str(ALPA / "code/hugsim")]
from batch_contract import exclusive, read, sha256, write
from actions import submitted

POPULATION = BASE / "resources/hugsim.json"
ARMS = ("aa", "bb", "ab", "ba", "polar_ab", "polar_ba", "ext_ab", "ext_ba", "mean")
CAMERA_NAMES = {"camera_front_wide_120fov": "CAM_FRONT", "camera_cross_left_120fov": "CAM_FRONT_LEFT",
                "camera_cross_right_120fov": "CAM_FRONT_RIGHT"}


def select(scenario, arms, seed, all_cases):
    population = read(POPULATION)
    if scenario:
        selected = [r for r in population if r["scenario_id"] in scenario]
        if {r["scenario_id"] for r in selected} != set(scenario):
            raise ValueError("Unknown HUGSIM scenario")
    elif all_cases:
        selected = population
    else:
        groups = defaultdict(list)
        for row in population:
            groups[row["reconstruction"]].append(row)
        def order(row):
            return hashlib.sha256(("factorial-policy-v1/" + row["scenario_id"]).encode()).hexdigest()
        selected = [min(rows, key=order) for rows in groups.values()]
    if not selected or len(set(arms)) != len(arms):
        raise ValueError("Empty scenario selection or repeated arms")
    return [dict(scenario_id=row["scenario_id"], reconstruction=row["reconstruction"], dataset=row["dataset"],
                 mode=row["mode"], load_HD_map=row["load_HD_map"], scenario=row["source"]["path"],
                 yaml_sha256=row["source"]["sha256"], model="qwen-factorial", controller="corrected_heading_v1",
                 arm=arm, seed=seed) for row in sorted(selected, key=lambda r: r["scenario_id"]) for arm in arms]


def protocol(cases):
    paths = [HERE / "actor.py", HERE / "run.py", HERE / "run.sh", HERE / "actions.py", HERE.parent / "operators.py",
             BASE / "code/audit.py", INTEGRATION / "code/hugsim_actor.py", INTEGRATION / "code/policy.py",
             ALPA / "code/hugsim/simulator.py", ALPA / "code/hugsim/nav_endpoint.py", POPULATION,
             QWEN / "weights/Qwen-Drive-1.0-4B/manifest.json"]
    return dict(cases=cases, hashes={str(p): sha256(p) for p in paths},
                heads={"a": "planner-sft", "b": "planner-rl"},
                controller="corrected_heading_v1", intervention_grid="first eight 2Hz points of ten; explicit ext_ arms add two future geometry points",
                observation="three RGB camera histories, ego state history and navigation command",
                noise="same expert noise seed and tensor digest across heads; session_seed + decision_step",
                candidates="both frozen heads computed from one recorded VLM cache in every arm")


def configure(simulator, private, output, needs_map):
    import torch
    source = simulator.RUNTIME
    runtime = private / "runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    if needs_map:
        with exclusive(output / ".map.lock", wait=True):
            maps = output / "map-cache"
            if not maps.exists():
                temporary = output / f".map-{uuid4().hex}"
                shutil.copytree(source / "map_cache", temporary)
                temporary.rename(maps)
        if not (runtime / "map_cache").exists():
            (runtime / "map_cache").symlink_to(maps, target_is_directory=True)
    else:
        (runtime / "map_cache").mkdir(exist_ok=True)
    if not (runtime / "deps").exists():
        (runtime / "deps").symlink_to(source / "deps", target_is_directory=True)
    if (torch.version.cuda or "").startswith("12."):
        native = runtime / "native"
        native.mkdir(exist_ok=True)
        for name in ("gsplat", "simple_knn", "tinycudann", "tinycudann_bindings"):
            build = "hugsim-sdk20" if name in ("gsplat", "simple_knn") else "alpasim-sdk20"
            lib = INTEGRATION / "work" / build / "native" / name
            if not lib.is_dir():
                raise FileNotFoundError(lib)
            if not (native / name).exists():
                (native / name).symlink_to(lib, target_is_directory=True)
    elif not (runtime / "native").exists():
        (runtime / "native").symlink_to(source / "native", target_is_directory=True)
    simulator.RUNTIME = runtime
    simulator.simulator_environment(private / "scratch")
    simulator.CAMERAS_BY_MODEL = {"qwen-factorial": tuple(CAMERA_NAMES)}
    simulator.CAMERAS = CAMERA_NAMES
    simulator.policy_rgb = lambda obs, info, model: {cam: obs["rgb"][cam] for cam in CAMERA_NAMES.values()}


def receipt_dir(output, case):
    return output / "episodes" / case["scenario_id"] / str(case["seed"]) / case["arm"]


def validate(attempt, result, case):
    trace = attempt / "factor-plans.jsonl"
    frames = []
    for i, raw in enumerate(trace.read_text().splitlines()):
        row = json.loads(raw)
        if row["step"] != i or row["seed"] != case["seed"]+i or row["arm"] != case["arm"]:
            raise ValueError(f"Wrong step in {trace}")
        planned, lengths = submitted(row["il"], row["rl"], case["arm"])
        np.testing.assert_array_equal(planned, row["submitted"])
        if lengths != row["lengths"]:
            raise ValueError("Stored plan lengths differ from the native sources")
        frames.append(row)
    if not frames or len(frames) != result["frames"]:
        raise ValueError(f"Incorrect number of frames in {trace}")
    if result["official_metrics_sha256"] != sha256(attempt / "OFFICIAL_METRICS.json"):
        raise ValueError("Official metrics and receipt differ")
    return dict(rows=len(frames), first_input_sha256=frames[0]["input_sha256"],
                first_noise_sha256=frames[0]["noise_sha256"], first_reasoning_sha256=frames[0]["reasoning_sha256"],
                mean_actor_ms=float(np.mean([r["compute_ms"] for r in frames])), trace_sha256=sha256(trace))


def rank_run(output, rank, world):
    import simulator
    from nav_endpoint import install

    class Actor(simulator.Actor):
        def __init__(self, log):
            p, c = socket.socketpair()
            self.pipe = Connection(p.detach())
            args = [INTEGRATION / "code/run_model.sh", HERE / "actor.py", str(c.fileno())]
            try:
                with c, log.open("x") as stream:
                    self.worker = subprocess.Popen(args, pass_fds=(c.fileno(),), stdout=stream, stderr=subprocess.STDOUT)
                self.device = self.receive("READY", 420)
            except BaseException:
                self.close()
                raise

        def request(self, expected, *args):
            if expected == "BEGIN":
                args = (*args, self.arm, str(self.directory))
            return super().request(expected, *args)

    cases = read(output / "protocol.json")["cases"]
    private = output / f"rank-{rank:02}"
    private.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, simulator.stop)
    signal.signal(signal.SIGINT, simulator.stop)
    configure(simulator, private, output, any(r["load_HD_map"] for r in cases))
    install()
    actor = None
    try:
        # Stagger the initial work and let any free rank claim remaining episodes.
        for case in (cases[rank::world] + cases):
            root = receipt_dir(output, case)
            root.mkdir(parents=True, exist_ok=True)
            with (root / ".lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                target = root / "accepted.json"
                if target.is_file():
                    if read(target)["case"] != case:
                        raise ValueError(f"Wrong case in {target}")
                    continue
                if actor is None:
                    actor = Actor(private / f"actor-{uuid4().hex}.log")
                attempt = root / f"attempt-{uuid4().hex}"
                attempt.mkdir()
                actor.arm, actor.directory = case["arm"], attempt
                result = simulator.run_episode(actor, case, attempt)
                actor.request("END")
                metrics = result["raw_official_scores"]
                evidence = validate(attempt, result, case)
                write(target, dict(case=case, episode=str(attempt), score=metrics, evidence=evidence,
                                   seconds=result["episode_seconds"], frames=result["frames"],
                                   terminal=result["terminal"], simulator_seed=result["simulator_seed"]))
                print(case["scenario_id"], case["arm"], result["frames"], metrics, flush=True)
    finally:
        if actor is not None:
            actor.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", help="Name of the output under logs/hug")
    p.add_argument("--scenario", action="append")
    p.add_argument("--all-configs", action="store_true")
    p.add_argument("--seed", type=int, default=20261122)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=["aa", "bb", "ab", "ba"])
    p.add_argument("--rank", type=int)
    p.add_argument("--world", type=int, default=1)
    p.add_argument("--manifest-only", action="store_true")
    args = p.parse_args()
    if Path(args.run).name != args.run or args.run in (".", "..", ""):
        p.error("Use one output directory name")
    out = LOGS / args.run
    out.mkdir(parents=True, exist_ok=True)
    if args.rank is not None:
        rank_run(out, args.rank, args.world)
        return
    cases = select(args.scenario, args.arms, args.seed, args.all_configs)
    meta = protocol(cases)
    with exclusive(out / ".driver.lock"):
        path = out / "protocol.json"
        if path.exists() and read(path) != meta:
            raise ValueError("Protocol changed; use a new run name")
        frozen = out / "frozen-code"
        frozen.mkdir(exist_ok=True)
        for module in ("operators.py",):
            original = HERE.parent / module
            copy = frozen / module
            if not copy.exists():
                shutil.copy2(original, copy)
            if sha256(copy) != meta["hashes"][str(original)]:
                raise ValueError("Frozen operator differs from the registered protocol")
        write(path, meta)
        if args.manifest_only:
            return
        devices = os.getenv("CUDA_VISIBLE_DEVICES", "0").split(",")
        if not all(devices) or len(set(devices)) != len(devices):
            raise ValueError("Invalid accelerator mask")
        workers = []
        try:
            for rank, device in enumerate(devices[:len(cases)]):
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": device, "HUG_FACTOR_FROZEN": str(frozen)}
                logfile = out / f"worker-{rank:02}.log"
                with logfile.open("a") as stream:
                    workers.append(subprocess.Popen([sys.executable, "-B", __file__, args.run, "--rank", str(rank),
                                                     "--world", str(min(len(devices),len(cases)))],
                                                    env=env, stdout=stream, stderr=subprocess.STDOUT))
            failed = [i for i, worker in enumerate(workers) if worker.wait()]
            if failed:
                raise RuntimeError(f"HUGSIM workers failed: {failed}. See worker logs in {out}")
        finally:
            for worker in workers:
                if worker.poll() is None:
                    worker.terminate()
            for worker in workers:
                worker.wait()
        receipts = [read(receipt_dir(out, case) / "accepted.json") for case in cases]
        if [r["case"] for r in receipts] != cases:
            raise ValueError("Some episode receipts have the wrong case")
        write(out / "acceptance.json", dict(episodes=len(receipts), complete=True, protocol_sha256=sha256(path),
                                            receipts=receipts))
        print(f"Accepted {len(receipts)} episodes", flush=True)


if __name__ == "__main__":
    main()
