"""Run one staged batch with one resident AlpaSim deployment per assigned PPU."""

import argparse
import asyncio
import json
import logging
import os
import shutil
import signal
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic, sleep
from uuid import uuid4

import yaml

from campaign import DATA, PROJECT, TASK, asset_path, digest, ready, write_json

sys.path.insert(0, str(PROJECT / "config/nurec-ppu"))
from native_services import ensure_cpu_libraries, environments, service_stack, stop_service


def load_yaml(path):
    return yaml.safe_load(path.read_text())


def save_yaml(path, data):
    path.write_text(yaml.safe_dump(data, sort_keys=False))


def assignments(plan):
    """Keep all seeds of a scene on one worker, which reuses the resident scene."""
    clips = dict.fromkeys(case["clip_id"] for case in plan["cases"])
    ranks = {clip: i % plan["ranks"] for i, clip in enumerate(clips)}
    result = [[] for _ in range(plan["ranks"])]
    enough_scenes = len(clips) >= plan["ranks"]
    for index, case in enumerate(plan["cases"]):
        rank = ranks[case["clip_id"]] if enough_scenes else index % plan["ranks"]
        result[rank].append(case)
    return result


def prepare_worker(plan, cases, run, port_base):
    model = plan["model"]
    recog = model in ("recog-il", "recog-rl")
    template = TASK / "config" / ("1.5" if recog else model)
    for name, expected in plan["configs"].items():
        if digest(template / name) != expected:
            raise RuntimeError(f"Worker config changed after staging: {name}")

    scenes = {case["clip_id"]: plan["scenes"][case["clip_id"]] for case in cases}
    assets = run / "artifacts"
    assets.mkdir()
    hoods = run / "hoods"
    hoods.mkdir()
    overrides = {clip: plan["hoods"][clip] for clip in scenes}
    save_yaml(run / "ego_mask_overrides.yaml", overrides)
    for bank in {entry["rig_config_id"] for entry in overrides.values()}:
        full_bank = DATA / "ego-textures/public_carline_transformed/banks" / bank
        if not full_bank.is_dir():
            raise FileNotFoundError(full_bank)
        (hoods / bank).symlink_to(full_bank, target_is_directory=True)
    configs = []
    for clip, row in scenes.items():
        if not ready(row):
            raise FileNotFoundError(f"Staged asset is unavailable: {clip}")
        source = asset_path(row)
        (assets / source.name).symlink_to(source)
        start = row["event_t0_us"]
        configs.append({"source": {"clip_id": clip, "usdz_uuid": row["uuid"]},
                        "policy_start_us": "AUTO" if start == "AUTO" else int(start)})

    user = load_yaml(template / "generated-user-config-0.yaml")
    user["scenes"] = configs
    # Campaign receipts handle retries across batches, with a new output identity.
    user["max_rollout_retries"] = 0
    user["data_source_provider"]["usdz"].update(data_dir=str(assets), artifact_cache_size=1)
    user["prometheus"] = {"url": None, "worker_ports": [port_base]}
    for endpoint in user["endpoints"].values():
        if isinstance(endpoint, dict) and not endpoint.get("skip"):
            endpoint["n_concurrent_rollouts"] = 1
    simulation = user["simulation_config"]
    if "smoke_steps" in plan:
        simulation["n_sim_steps"] = plan["smoke_steps"]
    navigation = plan["navigation"]
    simulation["nav_instruction"] = {"source": navigation,
        "route_index_dir": str(DATA / "nav/v5_anonymized") if navigation == "recorded" else None}
    simulation["ego_mask_overrides_file"] = str(run / "ego_mask_overrides.yaml")
    if recog:
        simulation["cameras"] = [c for c in simulation["cameras"] if c["logical_id"] == "camera_front_wide_120fov"]
    network = load_yaml(template / "generated-network-config.yaml")
    for service, offset in (("driver", 5), ("renderer", 6), ("physics", 7), ("controller", 8)):
        endpoint, = network[service]["endpoints"]
        endpoint.update(address=f"127.0.0.1:{port_base + offset}", managed=False)
    evaluation = load_yaml(template / "eval-config.yaml")
    evaluation["video"]["render_video"] = False
    evaluation["num_processes"] = 1
    save_yaml(run / "user-config.yaml", user)
    save_yaml(run / "network-config.yaml", network)
    save_yaml(run / "eval-config.yaml", evaluation)
    save_yaml(run / "run_metadata.yaml", {"run_uuid": str(uuid4()), "run_name": model,
        "run_time": datetime.now(timezone.utc).isoformat(), "run_dir": str(run)})
    shutil.copyfile(template / "controller-config.yaml", run / "controller-config.yaml")
    driver_config = run / "driver-config.yaml"
    if plan.get("policy_variant") == "edge-single":
        driver = load_yaml(template / "driver-config.yaml")
        driver["model"]["num_trajectory_samples"] = 1
        driver["model"]["trajectory_selection"]["strategy"] = "ALWAYS_FIRST"
        save_yaml(driver_config, driver)
    else:
        shutil.copyfile(template / "driver-config.yaml", driver_config)
    if recog:
        command = ["/bin/bash", TASK / "code/run_recog_driver.sh", model, run / "driver-config.yaml"]
    else:
        command = [PROJECT / "bin/alpasim-driver-ppu", model, run / "driver-config.yaml"]
        if plan.get("edge_empty_geometry_nav"):
            if (model, navigation) != ("edge", "geometry"):
                raise ValueError("Empty geometry navigation fallback is restricted to Edge geometry")
            command.append("--edge-empty-geometry-nav")
        command.append("model.force_determinism=true")
    return user, network, command


async def simulate_cases(plan, cases, user, run, services, timeout):
    from alpasim_grpc.v0 import runtime_pb2
    from alpasim_runtime.config import SceneConfig
    from alpasim_runtime.daemon.engine import DaemonEngine
    from alpasim_runtime.scene_registry import scene_from_config
    from alpasim_utils.types import scene_to_proto
    from omegaconf import OmegaConf

    scenes = {}
    for item in user["scenes"]:
        config = OmegaConf.merge(OmegaConf.structured(SceneConfig), item)
        scene = scene_from_config(config)
        scenes[scene.source.source_id] = scene
    engine = DaemonEngine(user_config=str(run / "user-config.yaml"), network_config=str(run / "network-config.yaml"),
                          eval_config=str(run / "eval-config.yaml"), log_dir=str(run))
    receipts = run / "receipts"
    receipts.mkdir()
    failures = 0
    try:
        await engine.startup()
        for case in cases:
            if any(child.poll() is not None for child in services.values()):
                raise RuntimeError("A service exited before the next rollout")
            clip, seed = case["clip_id"], case["seed"]
            scene = scenes[clip]
            rollout_id = str(uuid4())
            spec = runtime_pb2.RolloutSpec(nr_rollouts=1, scene=scene_to_proto(scene), random_seed=seed,
                                          session_uuids=[rollout_id])
            request = runtime_pb2.SimulationRequest(rollout_specs=[spec])
            start = monotonic()
            result = await asyncio.wait_for(engine.simulate(request), timeout=timeout)
            rollout, = result.rollout_returns
            if rollout.rollout_spec != spec or (rollout.success and rollout.rollout_uuid != rollout_id):
                raise RuntimeError("Runtime result did not match the requested rollout identity")
            directory = run / "rollouts" / scene.scene_key / rollout_id
            success = rollout.success and all((directory / filename).is_file() for filename in ("rollout.asl", "metrics.parquet"))
            value = {**case, "model": plan["model"], "navigation": plan["navigation"], "rollout_uuid": rollout_id,
                     "success": success, "seconds": monotonic() - start, "rollout_directory": str(directory),
                     "error": rollout.error if not rollout.success else (None if success else "Missing ASL or metrics.parquet"),
                     "runtime": result.runtime_version.version_id, "renderer": result.nre_version.version_id,
                     "driver": result.driver_version.version_id, "physics": result.physics_version.version_id}
            if plan.get("policy_variant"):
                value["policy_variant"] = plan["policy_variant"]
            write_json(receipts / f"{clip}--{seed}.json", value)
            print(f"{clip} {seed} {'complete' if success else 'failed'} {value['seconds']:.1f}s", flush=True)
            failures += not success
    finally:
        await engine.shutdown()
    return int(failures > 0)


def worker(args, plan):
    import torch

    from native_services import NATIVE_PYTHON

    # The main process uses CPU Torch. Check the device in the driver's native interpreter.
    native_env, _ = environments()
    command = [NATIVE_PYTHON, "-B", "-c", '''
import torch
assert torch.cuda.device_count() == 1, torch.cuda.device_count()
device = torch.cuda.get_device_properties(0)
print(device)
assert (torch.ones(2, device="cuda") * 3).sum().item() == 6
''']
    with (args.output / "device.log").open("x") as log:
        subprocess.run(command, env=native_env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=180)
    torch.set_num_threads(1)
    cases = assignments(plan)[args.rank]
    user, network, command = prepare_worker(plan, cases, args.output, args.port_base)
    with service_stack(args.output, user, network, command, hoods=args.output / "hoods",
                       cache=args.output / "cache", startup_timeout=360) as services:
        return asyncio.run(simulate_cases(plan, cases, user, args.output, services, args.rollout_timeout))


def supervise(args, plan):
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")
    if len(devices) != plan["ranks"] or len(set(devices)) != len(devices) or "" in devices:
        raise RuntimeError(f"Require exactly {plan['ranks']} assigned CUDA devices, found {devices}")
    cores = sorted(os.sched_getaffinity(0))
    if len(cores) < len(devices):
        raise RuntimeError("Fewer allocated CPU cores than GPU workers")
    args.output.mkdir(parents=True)
    shutil.copyfile(args.plan, args.output / "batch.json")
    write_json(args.output / "execution.json", {"hostname": socket.gethostname(),
        "pool_task": os.getenv("COMPUTE_POOL_TASK"), "pool_node": os.getenv("COMPUTE_POOL_NODE"),
        "plan_sha256": digest(args.plan)})
    assignments_json = {}
    workers = {}
    assigned_cases = assignments(plan)
    try:
        for rank, device in enumerate(devices):
            if not assigned_cases[rank]:
                continue
            output = args.output / f"rank-{rank:02}"
            output.mkdir()
            cache = output / "cache"
            cache.mkdir()
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=device, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                       LOCAL_RANK="0", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                       NUMEXPR_MAX_THREADS="1", XDG_CACHE_HOME=str(cache), MPLCONFIGDIR=str(cache / "matplotlib"),
                       ALPASIM_NATIVE_CACHE_DIR=str(cache))
            rank_cores = cores[rank::len(devices)]
            assignments_json[str(rank)] = {"cuda_visible_device": device, "cpu_ids": rank_cores}
            command = ["taskset", "-c", ",".join(map(str, rank_cores)), sys.executable, "-B", __file__,
                       args.plan, output, "--rank", str(rank), "--port-base", str(args.port_base + 16 * rank),
                       "--rollout-timeout", str(args.rollout_timeout)]
            with (output / "runtime.log").open("x") as log:
                workers[rank] = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        write_json(args.output / "allocation.json", assignments_json)
        if os.getenv("COMPUTE_POOL_RUN_DIR"):
            sys.path.insert(0, str(PROJECT.parent / "compute-pool"))
            from poollib.monitor import progress

            while True:
                completed = sum(1 for path in args.output.glob("rank-*/receipts/*.json")
                                if json.loads(path.read_text())["success"])
                progress(completed, len(plan["cases"]), "alpasim_rollouts")
                if all(child.poll() is not None for child in workers.values()):
                    break
                sleep(15)
        statuses = {rank: child.wait() for rank, child in workers.items()}
        write_json(args.output / "exit-status.json", statuses)
        return int(any(statuses.values()))
    finally:
        for child in workers.values():
            stop_service(child, separate_session=False)


def request_stop(signum, frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--port-base", type=int, default=18800)
    parser.add_argument("--rollout-timeout", type=int, default=1500)
    parser.add_argument("--rank", type=int)
    args = parser.parse_args()
    args.plan = args.plan.resolve(strict=True)
    args.output = args.output.resolve()
    if not args.plan.is_relative_to(TASK / "work") or not args.output.is_relative_to(TASK / "work"):
        parser.error("Batch plans and output must be under the campaign work directory")
    ensure_cpu_libraries()
    signal.signal(signal.SIGTERM, request_stop)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    plan = json.loads(args.plan.read_text())
    if "policy_variant" in plan and (plan["model"], plan["policy_variant"]) != ("edge", "edge-single"):
        parser.error("Unknown batch policy variant")
    if plan.get("policy_variant") and os.getenv("COMPUTE_POOL_TASK"):
        node = socket.gethostname()
        if node != os.getenv("COMPUTE_POOL_NODE") or node.removesuffix("-master-0") not in plan["eligible_jobs"]:
            parser.error("Edge single-candidate jobs require a node from the approved DLC roster")
    return supervise(args, plan) if args.rank is None else worker(args, plan)


if __name__ == "__main__":
    raise SystemExit(main())
