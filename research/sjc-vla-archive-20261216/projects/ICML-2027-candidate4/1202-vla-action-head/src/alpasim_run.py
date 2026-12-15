"""Prepare or execute a matched, non-training AlpaSim eval875 shard."""

import argparse
import asyncio
from collections import defaultdict
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
from time import sleep

from alpasim_contract import (ALPA, BASE, CAMERA, DRIVER_PYTHON, GSPLAT, PROFILES, QWEN_INTEGRATION, SEED,
                              STEPS, TASK, TEMPLATE, WARMUP_US, choose_cases, digest,
                              pinned_sources, population, read, task_path, write)

ARMS = ("native", "direct")


def prior_stack():
    sys.path[:0] = [str(ALPA / "config/nurec-ppu"), str(BASE / "code")]
    import native_services
    import run_batch

    return native_services, run_batch


def frozen_hoods(cases):
    selected = {row["clip_id"] for row in cases}
    assigned = defaultdict(list)
    for path in sorted((BASE / "work/formal").glob("*recog-il*/plan.json")):
        prior = read(path)
        if prior["navigation"] != "recorded" or prior["model"] != "recog-il":
            continue
        for clip in prior["hoods"].keys() & selected:
            assigned[clip].append((prior["hoods"][clip], path))
    if assigned.keys() != selected:
        raise ValueError(f"Missing frozen public carline assignments for {selected - assigned.keys()}")
    for clip, rows in assigned.items():
        if any(item != rows[0][0] for item, _ in rows[1:]):
            raise ValueError(f"Historical carline assignments conflict for {clip}")
    return {clip: rows[0][0] for clip, rows in assigned.items()}, {
        str(path): digest(path) for _, path in {rows[0][1]: rows[0] for rows in assigned.values()}.values()}


def create_plan(args, root):
    suite = population()
    cases = choose_cases(suite, seed=args.seed, shard=args.shard, shards=args.shards, limit=args.smoke_limit)
    if args.ranks > len(cases):
        raise ValueError("Allocate no more ranks than scenes in the shard")
    hoods, manifests = frozen_hoods(cases)
    checkpoint = args.checkpoint.resolve(strict=True) if args.checkpoint else None
    if checkpoint is not None and not checkpoint.is_relative_to(TASK):
        raise ValueError("Use the current task's frozen direct checkpoint")
    return {"model": "recog-il", "navigation": "recorded", "cases": cases,
            "hoods": hoods, "hood_source_hashes": manifests, "ranks": args.ranks, "seed": args.seed,
            "scenes": {row["clip_id"]: suite[row["clip_id"]] for row in cases},
            "configs": {path.name: digest(path) for path in TEMPLATE.glob("*.yaml")},
            "source_sha256": pinned_sources(args.policy_module), "profile": args.profile,
            "output": str(root), "scope": {"shard": args.shard, "shards": args.shards, "smoke": args.smoke_limit is not None},
            "steps": args.smoke_steps if args.smoke_limit is not None else STEPS,
            "checkpoint": str(checkpoint) if checkpoint else None,
            "checkpoint_sha256": digest(checkpoint) if checkpoint else None,
            "feature_width": args.feature_width, "policy_module": args.policy_module}


def settings(plan, cases, run, port, arm):
    _, prior = prior_stack()
    selected = dict(plan)
    if plan["scope"]["smoke"]:
        selected["smoke_steps"] = plan["steps"]
    user, network, _ = prior.prepare_worker(selected, cases, run, port)
    sim = user["simulation_config"]
    if (sim["n_sim_steps"], sim["force_gt_duration_us"], sim["control_timestep_us"], sim["nav_instruction"]["source"]) != (
        plan["steps"], WARMUP_US, 100_000, "recorded"
    ) or sim["send_vectorized_observation"] or sim["send_recording_ground_truth"]:
        raise ValueError("Unexpected simulation setup or privileged observation is enabled")
    if [camera["logical_id"] for camera in sim["cameras"]] != [CAMERA]:
        raise ValueError("Expected only the frozen front-wide camera")
    command = [TASK / "src/alpasim_launch_driver.sh", "--config", run / "driver-config.yaml",
               "--trace", run / "input_trace", "--arm", arm, "--feature-width", str(plan["feature_width"]),
               "--policy-module", plan["policy_module"]]
    if arm == "direct" and plan["checkpoint"] is not None:
        command += ["--checkpoint", plan["checkpoint"]]
    return user, network, command


def configure_rank(root, profile):
    for key, subdir in (("TMPDIR", "tmp"), ("XDG_CACHE_HOME", "xdg"), ("MPLCONFIGDIR", "mpl"),
                        ("ALPASIM_NATIVE_CACHE_DIR", "nurec"), ("QWEN_DRIVE_RUN_CACHE", "qwen"),
                        ("TORCH_HOME", "torch"), ("TRITON_CACHE_DIR", "triton"), ("HF_HOME", "hf")):
        path = root / "cache" / subdir
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    os.environ.update(LOCAL_RANK="0", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                      QWEN_DRIVE_ALPAMAYO_ROOT=str(ALPA))
    if profile == "sdk20":
        os.environ["QWEN_DRIVE_NUREC_PROFILE"] = str(PROFILES[profile])
    else:
        os.environ.pop("QWEN_DRIVE_NUREC_PROFILE", None)


def check_node_runtime(native, profile, policy_module="policy", feature_width=384):
    sdk_root = Path(os.environ.get("CUDA_HOME", "/usr/local/PPU_SDK/CUDA_SDK"))
    sdk_lib = sdk_root / "lib64"
    runtimes = [major for major in (12, 13) if (sdk_lib / f"libcudart.so.{major}").is_file()]
    expected = {"sdk20": 12, "sdk22": 13}[profile]
    if expected not in runtimes or (expected == 12 and 13 in runtimes):
        raise ValueError(f"{profile} expects PPU SDK CUDA {expected} at {sdk_lib}. Detected {runtimes}")
    gsplat = GSPLAT[profile].resolve(strict=True)
    executable = Path(os.environ.get("C4_ALPASIM_DRIVER_PYTHON", DRIVER_PYTHON)).absolute()
    executable.resolve(strict=True)
    native_env, _ = native.environments()
    native_env.update(CUDA_VISIBLE_DEVICES="", PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
                      PYTHONPATH=str(TASK / "src"))
    probe = ("import importlib,json,sys,torch,torchvision\n"
             "policy=importlib.import_module(sys.argv[1]).DrivingPolicy\n"
             "print(json.dumps([torch.__version__,torch.version.cuda,torchvision.__version__,"
             "getattr(policy,'feature_width',384),callable(getattr(policy,'from_features',None))]))")
    result = subprocess.run([str(executable), "-B", "-c", probe, policy_module],
                            text=True, capture_output=True, check=True, timeout=30, env=native_env)
    torch_version, torch_cuda, vision_version, policy_width, has_entry = json.loads(result.stdout.strip().splitlines()[-1])
    if torch_cuda is None:
        raise ValueError("Driver interpreter contains a CPU-only Torch build")
    if not has_entry or policy_width != feature_width:
        raise ValueError(f"{policy_module}.DrivingPolicy must expose from_features with width {feature_width}. "
                         f"Declared width: {policy_width}, from_features: {has_entry}")
    return {"profile": profile, "sdk_root": str(sdk_root), "sdk_cudart_majors": runtimes,
            "gsplat_core": str(gsplat), "driver_python": str(executable),
            "torch": torch_version, "torch_built_cuda": torch_cuda, "torchvision": vision_version,
            "policy_module": policy_module, "policy_feature_width": policy_width}


def worker(args, root):
    native, prior = prior_stack()
    native.ensure_cpu_libraries()
    plan = read(root / "plan.json")
    if plan["checkpoint"] is None or digest(plan["checkpoint"]) != plan["checkpoint_sha256"]:
        raise ValueError("The paired shard requires the unchanged frozen direct checkpoint")
    if pinned_sources(plan["policy_module"]) != plan["source_sha256"]:
        raise ValueError("AlpaSim source bindings have changed")
    rank = args.rank
    rank_root = root / f"rank-{rank:02}"
    assigned = plan["cases"][rank::plan["ranks"]]
    if not assigned:
        raise ValueError("No assigned scenes")
    native.PROJECT = QWEN_INTEGRATION
    port = args.port_base + 16 * rank
    statuses = {}
    for arm in ARMS:
        arm_root = rank_root / arm
        arm_root.mkdir(parents=True, exist_ok=False)
        configure_rank(arm_root, plan["profile"])
        user, network, command = settings(plan, assigned, arm_root, port, arm)
        with native.service_stack(arm_root, user, network, command, hoods=arm_root / "hoods",
                                  cache=arm_root / "cache", startup_timeout=420) as processes:
            statuses[arm] = asyncio.run(prior.simulate_cases({"model": arm, "navigation": "recorded"}, assigned,
                                             user, arm_root, processes, args.timeout))
    write(rank_root / "rank-status.json", statuses)
    return int(any(statuses.values()))


def supervise(args, root, plan):
    native, _ = prior_stack()
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")
    cores = sorted(os.sched_getaffinity(0))
    if len(devices) != plan["ranks"] or len(set(devices)) != len(devices) or "" in devices or len(cores) < len(devices):
        raise ValueError("Require the requested number of assigned PPUs and at least one CPU per rank")
    write(root / "runtime-abi.json", check_node_runtime(native, plan["profile"], plan["policy_module"], plan["feature_width"]))
    processes = {}
    try:
        for rank, device in enumerate(devices):
            rank_root = root / f"rank-{rank:02}"
            rank_root.mkdir()
            masked = dict(os.environ, CUDA_VISIBLE_DEVICES=device)
            limits = ",".join(str(x) for x in cores[rank::len(devices)])
            command = ["taskset", "-c", limits, sys.executable, "-B", __file__, "--output", str(root),
                       "--rank", str(rank), "--port-base", str(args.port_base), "--timeout", str(args.timeout)]
            with (rank_root / "supervisor.log").open("x") as log:
                processes[rank] = subprocess.Popen(command, env=masked, stdout=log, stderr=subprocess.STDOUT)
        if os.environ.get("COMPUTE_POOL_RUN_DIR"):
            sys.path.insert(0, str(TASK.parents[1] / "compute-pool"))
            from poollib.monitor import progress

            while any(child.poll() is None for child in processes.values()):
                successful = sum(read(path)["success"] for path in root.glob("rank-*/*/receipts/*.json"))
                progress(successful, len(plan["cases"]) * len(ARMS), "paired_alpasim_rollouts")
                sleep(15)
        statuses = {str(rank): child.wait() for rank, child in processes.items()}
        write(root / "exit-status.json", statuses)
        return int(any(statuses.values()))
    finally:
        for child in processes.values():
            native.stop_service(child, separate_session=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--profile", choices=PROFILES, default="sdk22")
    parser.add_argument("--feature-width", type=int, choices=(384, 1536), default=384)
    parser.add_argument("--policy-module", default="policy")
    parser.add_argument("--smoke-limit", type=int)
    parser.add_argument("--smoke-steps", type=int, default=45)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--rank", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--port-base", type=int, default=23800)
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()
    root = task_path(args.output)

    def request_stop(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, request_stop)
    if args.rank is not None:
        return worker(args, root)
    if not 1 <= args.ranks or not 30 <= args.smoke_steps < STEPS or not 1024 <= args.port_base < 65535 - 16 * args.ranks:
        parser.error("Invalid allocated ranks, smoke duration or port range")
    if args.checkpoint is None and not args.plan_only:
        parser.error("GPU rollout requires a frozen --checkpoint")
    if root.exists():
        raise FileExistsError(root)
    plan = create_plan(args, root)
    root.mkdir(parents=True, exist_ok=False)
    write(root / "plan.json", plan)
    write(root / "launch.json", {"node": socket.gethostname(), "pool_task": os.environ.get("COMPUTE_POOL_TASK"),
                                 "plan_only": args.plan_only, "plan_sha256": digest(root / "plan.json")})
    if args.plan_only:
        return 0
    return supervise(args, root, plan)


if __name__ == "__main__":
    raise SystemExit(main())
