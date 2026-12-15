"""Team simulation lane with an optional shared driver on its assigned card."""

import asyncio
import os
import sys
import subprocess
import time
import json
from contextlib import ExitStack
from pathlib import Path
from uuid import uuid4

TEAM = Path("/mnt/data/alpasim/0.197.0-ppu22")
HERE = TEAM / "alpagym/releases/20261209-nurec-l3"
LOCAL = Path(__file__).resolve().parent
sys.path[:0] = [
    str(HERE),
    str(TEAM / "1121-first-baselines/code"),
    str(TEAM / "config/nurec-ppu"),
    str(TEAM / "alpagym"),
]
from run_batch import prepare_worker, save_yaml
from campaign import write_json
from native_services import environments, stop_service, wait_for_service, NATIVE_PYTHON
from adapters import ADAPTERS
from l3 import prepare_worker as prepare_l3_worker
from owner import alive


def rpc_snapshot(context):
    counters = {}
    families = {'alpasim_rpc_duration_seconds', 'alpasim_rpc_blocking_seconds',
                'alpasim_observation_barrier_seconds', 'alpasim_step_duration_seconds'}
    for family in context.registry.collect():
        if family.name in families:
            for sample in family.samples:
                if sample.name.endswith(('_count', '_sum')):
                    service = sample.labels.get('service', '')
                    method = sample.labels.get('method', '')
                    key = '/'.join(part for part in (sample.name, service, method) if part)
                    counters[key] = sample.value
    return counters


async def worker_telemetry(engine):
    from alpasim_runtime.telemetry.telemetry_context import _current_context

    # The inline AlpaSim worker installs its own registry on its task.
    worker = engine._worker_runtime._inline_task
    if worker is None:
        raise RuntimeError('RPC profiling requires the inline AlpaSim worker')
    async with asyncio.timeout(90):
        while (context := worker.get_context().get(_current_context)) is None:
            if worker.done():
                worker.result()
                raise RuntimeError('AlpaSim worker exited before telemetry started')
            await asyncio.sleep(0.05)
        return context


async def run(lane, cfg):
    from alpasim_grpc.v0 import runtime_pb2
    from alpasim_runtime.config import SceneConfig
    from alpasim_runtime.daemon.engine import DaemonEngine
    from alpasim_runtime.scene_registry import scene_from_config
    from alpasim_utils.types import scene_to_proto
    from omegaconf import OmegaConf

    plan = cfg["plan"]
    model = plan["model"]
    idx = cfg["index"]
    lane.mkdir(parents=True, exist_ok=False)
    l3_scenes = None
    if plan.get("renderer_backend") == "l3":
        user, network, l3_scenes = prepare_l3_worker(plan, lane, cfg["port"])
    else:
        user, network, _ = prepare_worker(plan, plan["cases"], lane, cfg["port"])
    user["simulation_config"]["send_recording_ground_truth"] = True
    if cfg.get('force_gt_frame_cache'):
        user['simulation_config']['force_gt_frame_cache'] = {
            'enabled': True, 'cache_dir': str(Path(cfg['cache']) / 'force-gt-frames'),
        }
    original = {r["source"]["clip_id"]: r for r in user["scenes"]}
    user["scenes"] = [dict(original[c], policy_start_us=original[c]["policy_start_us"] if start is None else start)
                      for c, start in cfg["scenario_starts"]]
    network["renderer"]["endpoints"][0]["address"] = f"127.0.0.1:{cfg['renderer_port']}"
    batching = cfg.get("batched_driver")
    if batching:
        network["driver"]["endpoints"][0]["address"] = f"127.0.0.1:{batching['port']}"
    save_yaml(lane / "network-config.yaml", network)
    save_yaml(lane / "user-config.yaml", user)
    replay = lane / "replay"
    replay.mkdir()
    if batching:
        registry = Path(batching["root"])
        for folder in ("members", "sessions"):
            (registry / folder).mkdir(parents=True, exist_ok=True)
        write_json(registry / "members" / f"{idx}.json",
                   dict(replay=str(replay), control=cfg["control"]))
    native, cpu = environments()
    native.update(
        ALPAGYM_REPLAY=str(replay),
        NODE16_MODEL=model,
        NODE16_SCOPE=cfg["scope"],
        NODE16_CONTROL=cfg["control"],
        PYTHONPATH=str(TEAM / "public/tools" / ADAPTERS[model].sdk / "src"),
    )
    adapter = ADAPTERS[model]
    cache = Path(cfg["cache"])
    renderer_env = dict(native, CUDA_VISIBLE_DEVICES=str(cfg["renderer_device"]))
    driver_env = dict(native, CUDA_VISIBLE_DEVICES=str(cfg["driver_device"]))
    if cfg.get("driver_cpu_threads", 1) != 1:
        cpu_threads = str(cfg["driver_cpu_threads"])
        driver_env.update(OMP_NUM_THREADS=cpu_threads, MKL_NUM_THREADS=cpu_threads,
                          OPENBLAS_NUM_THREADS=cpu_threads)
    commands = {
        "driver": (
            [
                NATIVE_PYTHON,
                "-B",
                HERE / "driver.py",
                "--config-path",
                lane,
                "--config-name",
                "driver-config.yaml",
                "host=127.0.0.1",
                f"model.model_type={adapter.driver}",
                f"model.checkpoint_path=/mnt/LLM_weight/nvidia/{adapter.weights}",
                "model.force_determinism=true",
                "model.diffusion_expert_cuda_graph=false",
                f"output_dir={lane / 'driver'}",
                f"hydra.run.dir={lane / 'hydra'}",
            ],
            driver_env,
        ),
        "physics": (
            [
                NATIVE_PYTHON,
                "-B",
                "-m",
                "alpasim_physics.server",
                "--host=127.0.0.1",
                "--device=cpu",
                f"--artifact-glob={lane}/artifacts/**/*.usdz",
                "--use-ground-mesh=true",
                "--cache-size=2",
            ],
            dict(native, CUDA_VISIBLE_DEVICES="", WARP_CACHE_PATH=str(cache / "warp")),
        ),
        "controller": (
            [
                sys.executable,
                "-B",
                "-m",
                "alpasim_controller.server",
                "--host=127.0.0.1",
                f"--log_dir={lane / 'controller'}",
                f"--config={lane / 'controller-config.yaml'}",
            ],
            cpu,
        ),
    }
    # NuRec keeps mutable camera and scene state. Isolate simultaneous streams by process.
    commands["renderer"] = (
        [
            TEAM / "bin/nurec-ppu",
            "serve-alpasim",
            "--host=127.0.0.1",
            f"--artifact-glob={lane}/artifacts/**/*.usdz",
            "--renderer=gsplat",
            f"--egocar-hood-dir={lane / 'hoods'}",
            "--enable-editing-actors",
            "--cache-size=2",
            f"--max-workers={cfg.get('renderer_workers', 1)}",
            "--max-backends-per-scene=1",
            f"--download-cache-dir={cache / 'nurec-scenes'}",
        ],
        renderer_env,
    )
    if cfg.get('reuse_nonlinear_controller'):
        commands['controller'][0][2:4] = [LOCAL / 'warm_controller.py']
    if l3_scenes is not None and cfg["renderer_owner"]:
        settings = lane / "l3-scenes.json"
        write_json(settings, l3_scenes)
        runtime = Path(plan["l3_runtime"])
        renderer_env["PYTHONPATH"] = ":".join(map(str, [
            runtime / "site", runtime / "street_gaussians", TEAM / "public/alpasim/src/grpc",
        ]))
        renderer_env.update(ALPASIM_EGO_OVERLAY_ENABLED="0", ALPASIM_DIFIX_ENABLED="0")
        l3_python = TEAM / "public/envs/nurec-ppu-sdk22/bin/python"
        arguments = [l3_python, "-B", HERE / "l3_service.py", settings]
        if cfg.get("cache_rgb"):
            arguments.append("--rgb-cache")
        commands["renderer"] = (arguments, renderer_env)
    elif cfg.get("cache_rgb") and cfg["renderer_owner"]:
        arguments, env = commands["renderer"]
        launcher = LOCAL / 'render-shared-parallel' if cfg.get('renderer_workers', 1) > 1 else HERE / 'render-shared'
        commands["renderer"] = ([launcher, *arguments[2:]], env)
    if not cfg["renderer_owner"]:
        del commands["renderer"]
    if not batching and cfg["scope"] == "expert" and os.environ.get("ALPAGYM_OVERLAP_REPLAY_WRITE") == "1":
        commands["driver"][0][2] = LOCAL / "stream_driver.py"
    if batching:
        if batching["owner"]:
            command, env = commands["driver"]
            command[2] = LOCAL / "rollout_driver.py"
            command.append(f"inference.max_batch_size={batching['size']}")
            env["ALPAGYM_BATCH_DRIVER"] = str(registry)
            env["ALPAGYM_BATCH_WAIT_MS"] = str(batching.get("wait_ms", 0.))
            if cfg.get("batched_replay_overlap"):
                env["ALPAGYM_BATCH_REPLAY_OVERLAP"] = "1"
        else:
            del commands["driver"]
    (lane / "controller").mkdir(exist_ok=True)
    with ExitStack() as stack:
        children = {}
        for name, (cmd, env) in commands.items():
            addr = network[name]["endpoints"][0]["address"]
            port = addr.rsplit(":", 1)[1]
            arg = f"port={port}" if name == "driver" else f"--port={port}"
            log = stack.enter_context((lane / f"{name}.log").open("x"))
            cpus = cfg.get('role_cpu_affinity', {}).get(name)
            if cpus:
                cmd = [cfg['taskset'], '--cpu-list', cpus, *cmd]
            child = subprocess.Popen(
                [*cmd, arg], env=env, stdout=log, stderr=subprocess.STDOUT
            )
            children[name] = child
            stack.callback(stop_service, child, False)
        for name in ("driver", "renderer", "physics", "controller"):
            await asyncio.to_thread(
                wait_for_service,
                name,
                network[name]["endpoints"][0]["address"],
                children,
                900,
            )
        engine = DaemonEngine(
            user_config=str(lane / "user-config.yaml"),
            network_config=str(lane / "network-config.yaml"),
            eval_config=str(lane / "eval-config.yaml"),
            log_dir=str(lane),
        )
        scenes = {}
        for key, row in zip(cfg["scenario_starts"], user["scenes"], strict=True):
            sc = scene_from_config(
                OmegaConf.merge(OmegaConf.structured(SceneConfig), row)
            )
            scenes[tuple(key)] = sc
        seq = 0
        prefetch = cfg.get("prefetch", False)
        prefetch_nurec = cfg["renderer_owner"] and l3_scenes is None
        renderer_load = None

        def prepare(task):
            clip = task["clip"]
            scene = scenes[clip, task["policy_start_us"]]
            uid = str(uuid4())
            spec = runtime_pb2.RolloutSpec(
                nr_rollouts=1, scene=scene_to_proto(scene), random_seed=task["seed"],
                session_uuids=[uid],
            )
            return uid, scene, spec, runtime_pb2.SimulationRequest(rollout_specs=[spec])

        async def preload_renderer(clip):
            start = time.time()
            error = None
            try:
                await engine.prefetch_clip(clip)
            except Exception as exc:
                error = repr(exc)
            with (lane / "renderer-prefetch.jsonl").open("a") as stream:
                stream.write(json.dumps(dict(clip=clip, started_at=start, error=error)) + "\n")

        async def preload(index):
            nonlocal renderer_load
            path = lane / f"prefetch-{index}.json"
            while not path.is_file():
                await asyncio.sleep(.03)
            task = json.loads(path.read_text())
            if prefetch_nurec and (renderer_load is None or renderer_load.done()):
                renderer_load = asyncio.create_task(preload_renderer(task["clip"]))
            return task, prepare(task)

        pending = None
        try:
            await engine.startup()
            rpc_context = await worker_telemetry(engine) if cfg.get('profile_rollout_rpc') else None
            write_json(
                lane / "ready.json",
                {
                    "index": idx,
                    "driver": cfg["driver_device"],
                    "renderer": cfg["renderer_device"],
                },
            )
            if prefetch:
                pending = asyncio.create_task(preload(seq))
            while True:
                cmdfile = lane / f"cmd-{seq}.json"
                if (lane / "stop").exists() or not alive(cfg["owner"]):
                    break
                if any(p.poll() is not None for p in children.values()):
                    raise RuntimeError("Resident service exited")
                if not cmdfile.exists():
                    await asyncio.sleep(0.08)
                    continue
                task = json.loads(cmdfile.read_text())
                clip, seed = task["clip"], task["seed"]
                staged_task, staged = (pending.result() if pending and pending.done() else (None, None))
                hit = staged_task == task
                uid, sc, spec, request = staged if hit else prepare(task)
                if pending:
                    pending.cancel()
                    pending = asyncio.create_task(preload(seq + 1))
                tick = time.monotonic()
                started_at = time.time()
                if prefetch:
                    with (lane / "prefetch.jsonl").open("a") as stream:
                        stream.write(json.dumps(dict(started_at=started_at, hit=hit, group=task["group"])) + "\n")
                route = registry / "sessions" / f"{uid}.json" if batching else None
                if route is not None:
                    write_json(route, dict(replay=str(replay), policy=json.loads(Path(cfg["control"]).read_text())))
                rpc_before = rpc_snapshot(rpc_context) if rpc_context is not None else {}
                try:
                    ret = await asyncio.wait_for(
                        engine.simulate(request), 600
                    )
                finally:
                    if route is not None:
                        route.unlink()
                (rr,) = ret.rollout_returns
                if not rr.success or rr.rollout_uuid != uid or rr.rollout_spec != spec:
                    raise RuntimeError(f"Failed simulation {uid}: {rr.error}")
                ep = lane / f"episode-{seq}"
                ep.mkdir()
                (ep / "receipts").mkdir()
                (ep / "replay").symlink_to(replay, target_is_directory=True)
                (ep / "driver-config.yaml").symlink_to(lane / "driver-config.yaml")
                write_json(
                    ep / "plan.json", {"cases": [{"clip_id": clip, "seed": seed}]}
                )
                folder = lane / "rollouts" / sc.scene_key / uid
                write_json(
                    ep / "receipts" / f"{seed}.json",
                    dict(
                        success=True,
                        rollout_uuid=uid,
                        rollout_directory=str(folder),
                        clip_id=clip,
                        seed=seed,
                        model=model,
                        navigation=plan["navigation"],
                    ),
                )
                row = dict(
                    episode=str(ep), replay=str(replay / uid), uuid=uid,
                    group=task["group"], policy_start_us=task["policy_start_us"], seed=seed,
                    seconds=time.monotonic() - tick, simulation_start_epoch_s=started_at,
                    simulation_finish_epoch_s=time.time(), lane=idx,
                )
                if rpc_context is not None:
                    row['rpc_profile'] = {key: value - rpc_before.get(key, 0.)
                                          for key, value in rpc_snapshot(rpc_context).items()}
                write_json(lane / f"done-{seq}.json", row)
                seq += 1
        finally:
            if pending:
                pending.cancel()
            if renderer_load:
                renderer_load.cancel()
                await asyncio.gather(renderer_load, return_exceptions=True)
            await engine.shutdown()


if __name__ == "__main__":
    cfg = json.loads(Path(sys.argv[1]).read_text())
    asyncio.run(run(Path(cfg["lane"]), cfg))
