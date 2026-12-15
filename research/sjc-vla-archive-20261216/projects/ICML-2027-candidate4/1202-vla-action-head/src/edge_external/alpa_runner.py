"""Run and accept six-camera G2 AlpaSim evaluations on the frozen eval875 suite."""
import argparse
import asyncio
import csv
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys

import numpy as np

from policy import ARMS, HERE, RUNTIME, TASK, fingerprint, read, sha, weights

sys.path.append(str(HERE.parent))
from alpasim_audit import config_identity, validate_session
from alpasim_contract import BASE, QWEN_INTEGRATION, SEED, SIM_RPC_VERSIONS, STEPS, WARMUP_US, population, write
from alpasim_paired import bootstrap, metrics
from alpasim_run import configure_rank, frozen_hoods, prior_stack


EDGE_CONFIG = BASE / 'config/edge'
SFT_PYTHON = TASK.parents[1] / 'Alpamayo/1127-batch4-edge-navsim-posttraining/work/ppu-venv/bin/python'
EXPECTED_DRIVER = 'candidate4-edge-g2-driver-0.151.0'


def settings(root, plan, assigned, port):
    _, prior = prior_stack()
    user, network, _ = prior.prepare_worker(plan, assigned, root, port)
    sim = user['simulation_config']
    if (sim['n_sim_steps'], sim['force_gt_duration_us'], sim['control_timestep_us'], sim['nav_instruction']['source']) != (
            plan.get('smoke_steps', STEPS), WARMUP_US, 100_000, 'recorded'):
        raise ValueError('Changes to the fixed AlpaSim simulator or recorded navigation')
    if len(sim['cameras']) != 6 or sim['send_vectorized_observation'] or sim['send_recording_ground_truth']:
        raise ValueError('Expected six native Edge camera streams and causal inputs')
    return user, network


def profiles():
    sdk = Path(os.environ.get('CUDA_HOME', '/usr/local/PPU_SDK/CUDA_SDK')) / 'lib64'
    if (sdk / 'libcudart.so.13').is_file():
        return 'sdk22'
    if (sdk / 'libcudart.so.12').is_file():
        return 'sdk20'
    raise ValueError(f'No supported PPU runtime at {sdk}')


def run_worker(root, plan, rank, port):
    native, prior = prior_stack()
    native.PROJECT = QWEN_INTEGRATION
    os.environ['PYTHONPATH'] = ''
    assigned = plan['cases'][rank::plan['ranks']]
    for arm in plan['arms']:
        dest = root / f'rank-{rank:02}' / arm
        if (dest / 'complete.json').is_file():
            if read(dest / 'complete.json') != {'cases': assigned, 'plan_sha256': sha(root / 'plan.json'), 'arm': arm}:
                raise ValueError(f'Changed source within completed rank {dest}')
            continue
        if dest.exists():
            index = sum(1 for _ in dest.parent.glob(f'.{arm}-attempt-*'))
            dest.rename(dest.with_name(f'.{arm}-attempt-{index:02}'))
        dest.mkdir(parents=True)
        configure_rank(dest, profiles())
        # The same device compiles the same renderer for each sequential arm.
        os.environ['QWEN_DRIVE_RUN_CACHE'] = str(dest.parent / 'cache' / 'qwen')
        for name in ('TORCHINDUCTOR_CACHE_DIR', 'HF_MODULES_CACHE', 'TORCH_EXTENSIONS_DIR', 'CUDA_CACHE_PATH', 'WARP_CACHE_PATH'):
            location = dest / 'cache' / name.lower()
            location.mkdir(parents=True, exist_ok=True)
            os.environ[name] = str(location)
        user, network = settings(dest, plan, assigned, port + rank * 16)
        command = [SFT_PYTHON, '-B', HERE / 'alpa_policy_server.py', '--config', dest / 'driver-config.yaml',
                   '--trace', dest / 'input_trace', '--arm', arm]
        if 'smoke_steps' in plan:
            command.append('--engineering')
        with native.service_stack(dest, user, network, command, hoods=dest / 'hoods', cache=dest / 'cache', startup_timeout=600) as processes:
            status = asyncio.run(prior.simulate_cases({'model': arm, 'navigation': 'recorded'}, assigned,
                                                       user, dest, processes, 1800))
        if status:
            raise RuntimeError(f'Native AlpaSim returned a failed rollout at {dest}')
        write(dest / 'complete.json', {'cases': assigned, 'plan_sha256': sha(root / 'plan.json'), 'arm': arm})


def source_bindings():
    _, prior = prior_stack()
    configs = {name: sha(EDGE_CONFIG / name) for name in ('generated-user-config-0.yaml', 'generated-network-config.yaml',
               'controller-config.yaml', 'driver-config.yaml', 'eval-config.yaml')}
    samples = [Path(__file__), HERE / 'policy.py', HERE / 'alpa_policy_server.py', Path(prior.__file__),
               TASK.parents[1] / 'Alpamayo/config/nurec-ppu/native_services.py']
    return configs, {str(path): sha(path) for path in samples}


def make_plan(root, args, devices):
    suite = population()
    clips = sorted(suite)
    gates = clips[:16]
    if args.mode == 'engineering':
        clips = gates[:1]
    elif args.mode == 'gate':
        clips = gates
    else:
        clips = clips[16:][args.shard::args.shards]
    if len(clips) < len(devices):
        raise ValueError('More assigned PPUs than source clips')
    cases = [{'clip_id': clip, 'seed': SEED} for clip in clips]
    configs, sources = source_bindings()
    hood, manifests = frozen_hoods(cases)
    plan = {'model': 'edge', 'navigation': 'recorded', 'cases': cases, 'seed': SEED, 'configs': configs,
            'ranks': len(devices), 'scenes': {clip: suite[clip] for clip in clips}, 'hoods': hood,
            'hood_source_hashes': manifests, 'mode': args.mode, 'shard': args.shard, 'shards': args.shards,
            'arms': args.arms, 'source_sha256': sources, 'frozen_weights': weights()}
    if args.mode == 'engineering':
        plan['smoke_steps'] = 35
        if args.arms != list(ARMS[:2]):
            raise ValueError('Engineering run expects the main and winner arms')
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'plan.json').is_file():
        if read(root / 'plan.json') != plan:
            raise ValueError('The existing run has different frozen inputs')
    else:
        write(root / 'plan.json', plan)
    return plan


def selected_devices(mode):
    expected = 1 if mode == 'engineering' else 16
    devices = os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')
    if len(devices) != expected or len(set(devices)) != expected or not all(devices):
        raise ValueError(f'Expected {expected} individually assigned PPU devices')
    return devices


def supervise(root, args):
    native, _ = prior_stack()
    devices = selected_devices(args.mode)
    plan = make_plan(root, args, devices)
    cores = sorted(os.sched_getaffinity(0))
    processes = []
    for idx, device in enumerate(devices):
        rank = root / f'rank-{idx:02}'
        rank.mkdir(exist_ok=True)
        allocation = ','.join(map(str, cores[idx::len(devices)]))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=device)
        command = ['taskset', '-c', allocation, sys.executable, '-B', __file__, 'worker', str(root),
                   '--rank', str(idx), '--port', str(args.port)]
        with (rank / 'supervisor.log').open('a') as log:
            processes.append(subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT))
    try:
        statuses = [child.wait() for child in processes]
    finally:
        for child in processes:
            native.stop_service(child, separate_session=False)
    write(root / 'ranks.json', {'exit_codes': statuses, 'devices': devices, 'host': socket.gethostname(), 'profile': profiles()})
    if any(statuses):
        raise RuntimeError(f'PPU rank failure: {statuses}')
    data, _ = asyncio.run(gather([root], args.arms, full=False))
    write(root / 'accepted.json', {'status': 'VERIFIED_REAL_ALPASIM_ROLLOUTS', 'mode': args.mode,
                                  'scenes': len(data), 'arms': args.arms, 'devices': devices, 'plan_sha256': sha(root / 'plan.json')})


def checked_observation(row, path, step, seen_time):
    if row['decision'] != step or row['seed'] != SEED+step or row['t0_us'] <= seen_time:
        raise ValueError(f'Invalid native decision identity: {path}')
    poses = np.asarray(row['plan'], dtype=np.float32)
    if poses.shape != (8, 3) or not np.isfinite(poses).all() or fingerprint(poses) != row['plan_sha256']:
        raise ValueError(f'Invalid or modified actual pose output: {path}')
    if len(row['observation']['camera_slots']) != 22 or max(row['observation']['capture_offsets_us']) > 0:
        raise ValueError(f'No verified causal multi-camera policy call: {path}')


async def gather(roots, arms, full):
    paired, evaluator_config = {}, None
    shared_config = None
    for root in roots:
        plan = read(root / 'plan.json')
        if (full and 'smoke_steps' in plan) or read(root / 'ranks.json')['exit_codes'] != [0] * plan['ranks']:
            raise ValueError(f'Not an accepted run of the requested scope: {root}')
        for index in range(plan['ranks']):
            rank = root / f'rank-{index:02}'
            assigned = plan['cases'][index::plan['ranks']]
            for arm in arms:
                arm_root = rank / arm
                identity = config_identity(arm_root)
                common = identity[0], identity[3], identity[4]
                if shared_config is not None and shared_config != common:
                    raise ValueError('AlpaSim evaluator/controller or physical environment changed across arms')
                shared_config = common
                evaluator_config = arm_root / 'eval-config.yaml'
                for case in assigned:
                    clip = case['clip_id']
                    row = read(arm_root / 'receipts' / f'{clip}--{SEED}.json')
                    if (row['clip_id'], row['seed'], row['model'], row['navigation'], row['success'], row['driver']) != (
                            clip, SEED, arm, 'recorded', True, EXPECTED_DRIVER):
                        raise ValueError(f'Bad native rollout identity {clip}/{arm}')
                    if tuple(row[name] for name in ('runtime', 'renderer', 'physics')) != SIM_RPC_VERSIONS:
                        raise ValueError(f'Changed native replay software {clip}/{arm}')
                    directory = Path(row['rollout_directory']).resolve(strict=True)
                    if not directory.is_relative_to(arm_root) or directory.name != row['rollout_uuid']:
                        raise ValueError('Native rollout folder is not in its frozen arm')
                    await validate_session(directory / 'rollout.asl', SEED)
                    trace = arm_root / 'input_trace' / f"{row['rollout_uuid']}.jsonl"
                    with trace.open() as stream:
                        count, prior, first = 0, -1, None
                        for line in stream:
                            decision = json.loads(line)
                            checked_observation(decision, trace, count, prior)
                            if count == 0:
                                first = {key: decision[key] for key in ('t0_us', 'seed', 'command', 'observation')}
                            prior = decision['t0_us']
                            count += 1
                    if not count or len(first['observation'].get('capture_sha256', [])) != 22:
                        raise ValueError(f'Missing trace from all six cameras at {clip}/{arm}')
                    comparison = paired.setdefault(clip, {'first': first, 'arms': {}})
                    if comparison['first'] != first or arm in comparison['arms']:
                        raise ValueError(f'Nonpaired first observation or duplicate AlpaSim result {clip}/{arm}')
                    comparison['arms'][arm] = {'row': row, 'decisions': count, 'trace_sha256': sha(trace)}
    if full and set(paired) != set(population()):
        raise ValueError(f'Need the complete frozen eval875 population, found {len(paired)}')
    if any(set(value['arms']) != set(arms) for value in paired.values()):
        raise ValueError('Missing at least one requested policy on a scene')
    return paired, evaluator_config


def aggregate(root, batches, arms):
    _, _ = prior_stack()
    from aggregate_campaign import aggregate as evaluator

    paired, cfg = asyncio.run(gather(batches, arms, full=True))
    root.mkdir(parents=True, exist_ok=False)
    scores, totals, rules = {}, {}, {}
    clips = sorted(paired)
    for arm in arms:
        totals[arm] = evaluator([paired[clip]['arms'][arm]['row'] for clip in clips], root / arm, cfg)
        scores[arm], rules[arm] = metrics(root / arm / 'results-summary.json')
        if set(scores[arm]) != set(clips):
            raise ValueError(f'Official evaluator score coverage changed for {arm}')
        for clip in clips:
            if scores[arm][clip]['rollout_id'] != f"{SEED}__{paired[clip]['arms'][arm]['row']['rollout_uuid']}":
                raise ValueError(f'Score lacks requested live rollout at {clip}/{arm}')
    if any(rule != rules[arms[0]] for rule in rules.values()):
        raise ValueError('The official scoring criteria vary across arms')
    table = np.array([[scores[arm][clip]['score'] for arm in arms] for clip in clips])
    deltas = table[:, :1] - table[:, 1:]
    with (root / 'clips.csv').open('w') as out:
        csv.writer(out).writerows([['clip', *arms], *[[clip, *row] for clip, row in zip(clips, table, strict=True)]])
    write(root / 'first-and-native.json', paired)
    write(root / 'complete.json', {'status': 'ALPASIM_EVAL875_G2_OFFICIAL_COMPLETE', 'scenes': len(paired), 'seed': SEED,
                                  'scores': dict(zip(arms, table.mean(0).tolist(), strict=True)), 'metrics': totals,
                                  'main_minus_comparators': {arm: {'mean': delta, 'paired_clip_ci95': ci}
                                  for arm, delta, ci in zip(arms[1:], deltas.mean(0).tolist(), bootstrap(deltas, 270986), strict=True)},
                                  'clips_sha256': sha(root / 'clips.csv'), 'trace_and_receipt_sha256': sha(root / 'first-and-native.json')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('engineering', 'gate', 'full', 'worker', 'aggregate'))
    parser.add_argument('root', type=Path)
    parser.add_argument('--rank', type=int)
    parser.add_argument('--port', type=int, default=23800)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=list(ARMS))
    parser.add_argument('--batches', nargs='+', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if not root.is_relative_to(RUNTIME / 'alpasim') or root == RUNTIME / 'alpasim':
        raise ValueError('Use an AlpaSim run inside runtime/edge-external/alpasim')
    if not 0 <= args.shard < args.shards or not 1024 <= args.port < 65000 or len(set(args.arms)) != len(args.arms):
        raise ValueError('Invalid shard, network allocation, or arm identity')
    if args.mode == 'worker':
        plan = read(root / 'plan.json')
        if source_bindings()[1] != plan['source_sha256']:
            raise ValueError('Changed frozen AlpaSim source binding')
        run_worker(root, plan, args.rank, args.port)
    elif args.mode == 'aggregate':
        aggregate(root, [path.resolve() for path in args.batches], args.arms)
    else:
        supervise(root, args)


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda sig, frame: sys.exit(143))
    main()
