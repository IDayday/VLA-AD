"""Run the team eval875 config with the TRACE PufferDrive driver."""

import argparse
import asyncio
import csv
import json
import logging
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import yaml


ROOT = Path(__file__).resolve().parents[1]
TEAM = Path('/mnt/data/alpasim/0.197.0-ppu22')
TEMPLATE = TEAM / '1121-first-baselines/config/edge'
MANIFEST = TEAM / 'public/manifests/nurec-26.01-eval875.csv'
SCENE_ROOT = Path('/mnt/data/alpasim/datasets/NuRec-26.01/all-usdzs')
CHECKPOINT = Path('/mnt/LLM_weight/Emerge-Lab/PufferDrive-3.0/k_scaled_0036_1000/final_model.pt')
CPU_ENV = TEAM / 'public/envs/alpasim-common'
BASELINE = TEAM / '1121-first-baselines/code'
PYTHON = CPU_ENV / 'bin/python'
SEEDS = (20261121, 20261122, 20261123)

os.environ.setdefault('ALPASIM_WORK_DIR', str(ROOT / 'output'))
sys.path.insert(0, str(BASELINE))
from campaign import digest, write_json
from run_batch import assignments, simulate_cases
from native_services import environments, service_stack, stop_service, wait_for_service


def config(path):
    return yaml.safe_load(path.read_text())


def put_yaml(path, value):
    path.write_text(yaml.safe_dump(value, sort_keys=False))


def prepare(args):
    with MANIFEST.open(newline='') as stream:
        manifest = list(csv.DictReader(stream))
    if len({row['clip_id'] for row in manifest}) != 875 or len(manifest) != 875:
        raise ValueError('Team eval875 manifest is not a unique 875-scene set')
    picked = manifest[args.shard::args.shards]
    if args.limit is not None:
        picked = picked[args.offset:args.offset + args.limit]
    if not picked or args.ranks < 1:
        raise ValueError('No scenes or workers selected')
    for row in picked:
        asset = SCENE_ROOT / f"{row['uuid']}.usdz"
        if asset.stat().st_size != int(row['bytes']):
            raise ValueError(f'Missing or incomplete NuRec artifact {asset}')
    scenes = {row['clip_id']: row for row in picked}
    cfg = config(TEMPLATE / 'generated-user-config-0.yaml')['simulation_config']
    plan = {'model': 'pufferdrive', 'navigation': 'recorded',
            'policy_variant': 'trace-privileged-2s' if args.actors == 'recorded' else 'trace-cv-2s',
            'warmup_us': args.warmup_us,
            'min_traffic_duration_us': cfg['min_traffic_duration_us'],
            'scene_root': str(SCENE_ROOT), 'scenes': scenes, 'ranks': args.ranks,
            'render': args.render, 'smoke_steps': args.steps, 'manifest_sha256': digest(MANIFEST),
            'checkpoint_sha256': digest(CHECKPOINT), 'configs': {p.name: digest(p) for p in TEMPLATE.glob('*.yaml')},
            'cases': [{'clip_id': clip, 'seed': seed} for clip in scenes for seed in (args.seed or SEEDS)]}
    if args.render:
        from alpasim_wizard.ego_hoods import generate_ego_hood_banks
        data = TEAM / 'public/alpasim/data'
        banks = args.plan.parent / 'hood-banks'
        plan['hood_banks'] = str(banks)
        plan['hoods'] = generate_ego_hood_banks(
            [str(data / 'ego-hood-transforms/public_carline.yaml')], str(data / 'scenes/ego_textures/public_carline.yaml'),
            str(banks), {clip: str(SCENE_ROOT / f"{row['uuid']}.usdz") for clip, row in scenes.items()},
            str(args.plan.with_suffix('.hoods.yaml')),
        )
        if set(plan['hoods']) != set(scenes):
            raise RuntimeError('Public carline hood mappings are incomplete')
    if args.plan.exists():
        raise FileExistsError(args.plan)
    write_json(args.plan, plan)
    print(f"{args.plan}  {len(scenes)} scenes  {len(plan['cases'])} rollouts", flush=True)


def setup_worker(plan, cases, args):
    out = args.output
    artifacts = out / 'artifacts'
    artifacts.mkdir()
    for name, expected in plan['configs'].items():
        if digest(TEMPLATE / name) != expected:
            raise RuntimeError(f'Frozen team config changed: {name}')
    scenes = []
    for clip in dict.fromkeys(case['clip_id'] for case in cases):
        row = plan['scenes'][clip]
        asset = Path(plan['scene_root']) / f"{row['uuid']}.usdz"
        (artifacts / asset.name).symlink_to(asset)
        start = row['event_t0_us']
        scenes.append({'source': {'clip_id': clip, 'usdz_uuid': row['uuid']},
                       'policy_start_us': 'AUTO' if start == 'AUTO' else int(start)})
    user = config(TEMPLATE / 'generated-user-config-0.yaml')
    user['scenes'] = scenes
    user['max_rollout_retries'] = 0
    user['data_source_provider']['usdz'].update(data_dir=str(artifacts), artifact_cache_size=1)
    user['prometheus'] = {'url': None, 'worker_ports': [args.port_base]}
    for endpoint in user['endpoints'].values():
        if isinstance(endpoint, dict) and not endpoint.get('skip'):
            endpoint['n_concurrent_rollouts'] = 1
    simulation = user['simulation_config']
    simulation.update(send_vectorized_observation=plan['policy_variant'] != 'trace-privileged-2s',
                      n_sim_steps=plan['smoke_steps'])
    if 'warmup_us' in plan:
        simulation['force_gt_duration_us'] = plan['warmup_us']
    simulation['nav_instruction']['route_index_dir'] = str(TEAM / 'public/alpasim/data/nav/v5_anonymized')
    hoods = None
    if plan['render']:
        overrides = {scene['source']['clip_id']: plan['hoods'][scene['source']['clip_id']] for scene in scenes}
        put_yaml(out / 'ego_mask_overrides.yaml', overrides)
        simulation['ego_mask_overrides_file'] = str(out / 'ego_mask_overrides.yaml')
        hoods = Path(plan['hood_banks'])
    else:
        user['endpoints']['renderer']['skip'] = True
        simulation['ego_mask_overrides_file'] = None
    network = config(TEMPLATE / 'generated-network-config.yaml')
    for service, offset in (('driver', 5), ('renderer', 6), ('physics', 7), ('controller', 8)):
        endpoint, = network[service]['endpoints']
        endpoint.update(address=f'127.0.0.1:{args.port_base + offset}', managed=False)
    scoring = config(TEMPLATE / 'eval-config.yaml')
    scoring['video']['render_video'] = False
    scoring['num_processes'] = 1
    for name, obj in (('user-config', user), ('network-config', network), ('eval-config', scoring)):
        put_yaml(out / f'{name}.yaml', obj)
    put_yaml(out / 'run_metadata.yaml', {'run_uuid': str(uuid4()), 'run_name': 'pufferdrive',
                                        'run_time': datetime.now(timezone.utc).isoformat(), 'run_dir': str(out)})
    shutil.copyfile(TEMPLATE / 'controller-config.yaml', out / 'controller-config.yaml')
    return user, network, hoods


@contextmanager
def services(plan, args, user, network, hoods):
    root = args.output
    cache = root / 'cache'
    command = [str(PYTHON), '-B', str(ROOT / 'code/puffer_driver.py'), '--plan', str(args.plan),
               '--cache', str(cache / 'maps'), '--checkpoint', str(CHECKPOINT)]
    native, cpu = environments()
    cpu['PYTHONPATH'] = os.pathsep.join(str(ROOT / 'vendor' / p) for p in ('PufferDrive', 'dependencies'))
    # Team's render bundle launches the driver with a port=<n> argument and its native environment.
    # Use a small wrapper to launch our CPU driver under the same process handling.
    if plan['render']:
        driver_command = ['env', f"LD_LIBRARY_PATH={cpu['LD_LIBRARY_PATH']}", f"PYTHONPATH={cpu['PYTHONPATH']}",
                          '/bin/bash', str(ROOT / 'code/driver_entry.sh'), *command]
        with service_stack(root, user, network, driver_command, hoods=hoods, cache=cache) as stack:
            yield stack
        return
    artifact_glob = str(root / 'artifacts/**/*.usdz')
    controller = root / 'controller'
    controller.mkdir()
    physics_env = dict(native, WARP_CACHE_PATH=str(cache / 'warp'), CUDA_VISIBLE_DEVICES='')
    commands = {
        'driver': (command, cpu),
        'controller': ([str(PYTHON), '-B', '-m', 'alpasim_controller.server', '--host=127.0.0.1',
                        f'--log_dir={controller}', f"--config={root / 'controller-config.yaml'}"], cpu),
        'physics': ([str(TEAM / 'public/envs/alpamayo-drivers-ppu22/bin/python'), '-B', '-m', 'alpasim_physics.server',
                     '--host=127.0.0.1', '--device=cpu', f'--artifact-glob={artifact_glob}',
                     '--use-ground-mesh=true', '--cache-size=1'], physics_env),
    }
    with ExitStack() as stack:
        children = {}
        for name, (argv, env) in commands.items():
            address = network[name]['endpoints'][0]['address']
            port = address.rsplit(':', 1)[-1]
            log = stack.enter_context((root / f'{name}.log').open('x'))
            proc = subprocess.Popen([*argv, f'--port={port}'], env=env, stdout=log, stderr=subprocess.STDOUT)
            children[name] = proc
            stack.callback(stop_service, proc, False)
        for name in children:
            wait_for_service(name, network[name]['endpoints'][0]['address'], children, 120)
        yield children


def worker(plan, args):
    from alpasim_runtime.events import policy as policy_event
    from alpasim_runtime.vectorized_observation import build_vectorized_observation

    def actor_observation(**kwargs):
        # This driver reads the complete static map once per scene. Re-serializing
        # the same road graph at every step dominates the gRPC volume.
        kwargs['vector_map'] = None
        return build_vectorized_observation(**kwargs)

    policy_event.build_vectorized_observation = actor_observation
    cases = assignments(plan)[args.rank]
    user, network, hoods = setup_worker(plan, cases, args)
    if not plan['render']:
        from alpasim_grpc.v0 import sensorsim_pb2
        from alpasim_runtime.services.sensorsim_service import SensorsimService
        from alpasim_runtime.worker import main as runtime_worker

        class CameraClockSensorsim(SensorsimService):
            """Keep the real recorded camera clock while omitting unused RGB rendering."""

            async def get_available_cameras(self, clip_id):
                entry = sensorsim_pb2.AvailableCamerasReturn.AvailableCamera
                result = []
                for camera in self._require_session_info().session_config.runtime_cameras:
                    height, width = camera.render_resolution_hw
                    definition = entry(logical_id=camera.logical_id)
                    definition.rig_to_camera.quat.w = 1.0
                    definition.intrinsics.resolution_h = height
                    definition.intrinsics.resolution_w = width
                    pinhole = definition.intrinsics.opencv_pinhole_param
                    pinhole.focal_length_x = pinhole.focal_length_y = float(width)
                    pinhole.principal_point_x = width / 2
                    pinhole.principal_point_y = height / 2
                    result.append(definition)
                return result

        runtime_worker.SensorsimService = CameraClockSensorsim
    with services(plan, args, user, network, hoods) as running:
        return asyncio.run(simulate_cases(plan, cases, user, args.output, running, args.rollout_timeout))


def run(plan, args):
    root = args.output
    root.mkdir(parents=True)
    shutil.copyfile(args.plan, root / 'batch.json')
    write_json(root / 'execution.json', {'hostname': socket.gethostname(), 'pool_task': os.getenv('COMPUTE_POOL_TASK'),
                                        'pool_node': os.getenv('COMPUTE_POOL_NODE'), 'plan_sha256': digest(args.plan)})
    _, cpu = environments()
    devices = os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')
    cores = sorted(os.sched_getaffinity(0))
    assert len(cores) >= plan['ranks'], 'Fewer available CPU cores than requested resident simulation stacks'
    children = {}
    paths = []
    statuses = {}
    try:
        for rank, cases in enumerate(assignments(plan)):
            if not cases:
                continue
            out = root / f'rank-{rank:02d}'
            cache = out / 'cache'
            cache.mkdir(parents=True)
            paths.append(out)
            env = dict(cpu, TMPDIR=str(cache), XDG_CACHE_HOME=str(cache), MPLCONFIGDIR=str(cache),
                       OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                       NUMEXPR_MAX_THREADS='1', POLARS_MAX_THREADS='1', PYTHONNOUSERSITE='1',
                       PYTHONDONTWRITEBYTECODE='1', ALPASIM_WORK_DIR=str(root),
                       CUDA_VISIBLE_DEVICES=devices[rank % len(devices)] if plan['render'] else '')
            affinity = ','.join(map(str, cores[rank::plan['ranks']]))
            cmd = ['taskset', '-c', affinity, str(PYTHON), '-B', __file__, 'run', str(args.plan), str(out),
                   '--rank', str(rank), '--port-base', str(args.port_base + 16 * rank),
                   '--rollout-timeout', str(args.rollout_timeout)]
            with (out / 'runtime.log').open('x') as log:
                children[rank] = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        if os.getenv('COMPUTE_POOL_RUN_DIR'):
            sys.path.insert(0, str(ROOT.parents[1] / 'compute-pool'))
            from poollib.monitor import progress

            while True:
                done = sum(sum(json.loads(f.read_text())['success'] for f in path.glob('receipts/*.json')) for path in paths)
                progress(done, len(plan['cases']), 'alpasim_rollouts')
                if all(child.poll() is not None for child in children.values()):
                    break
                time.sleep(8)
        statuses = {rank: child.wait() for rank, child in children.items()}
    finally:
        for child in children.values():
            stop_service(child, False)
    write_json(root / 'exit-status.json', statuses)
    return int(any(statuses.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    build = commands.add_parser('prepare')
    build.add_argument('plan', type=Path)
    build.add_argument('--shards', type=int, default=1)
    build.add_argument('--shard', type=int, default=0)
    build.add_argument('--limit', type=int)
    build.add_argument('--offset', type=int, default=0)
    build.add_argument('--steps', type=int, default=200)
    build.add_argument('--warmup-us', type=int, default=1_700_000)
    build.add_argument('--actors', choices=('recorded', 'cv'), default='recorded')
    build.add_argument('--ranks', type=int, required=True)
    build.add_argument('--seed', action='append', type=int, choices=SEEDS)
    build.add_argument('--render', action='store_true')
    simulate = commands.add_parser('run')
    simulate.add_argument('plan', type=Path)
    simulate.add_argument('output', type=Path)
    simulate.add_argument('--port-base', type=int, required=True)
    simulate.add_argument('--rollout-timeout', type=int, default=600)
    simulate.add_argument('--rank', type=int)
    args = parser.parse_args()
    args.plan = args.plan.resolve()
    if args.command == 'prepare':
        if args.shards < 1 or not 0 <= args.shard < args.shards:
            parser.error('Invalid deterministic shard selection')
        if args.warmup_us < 0 or args.warmup_us % 100_000 or args.warmup_us >= args.steps * 100_000:
            parser.error('Warmup must be a whole number of 100 ms steps shorter than the rollout')
        prepare(args)
        return 0
    args.output = args.output.resolve()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s %(message)s')
    plan = json.loads(args.plan.read_text())
    return run(plan, args) if args.rank is None else worker(plan, args)


if __name__ == '__main__':
    sys.exit(main())
