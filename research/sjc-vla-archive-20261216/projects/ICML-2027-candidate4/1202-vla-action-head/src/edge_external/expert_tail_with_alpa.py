"""Finish the outstanding native G2 episode alongside a frozen AlpaSim shard."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import navsafe_runner as nav
from navsafe_expert_comparison import EXPERT_NAMES, LOCAL, LOCAL_NAMES
from navsafe_live_comparisons import ready_episodes
from navsafe_shard_resume import PAIR_TIMEOUT_SECONDS, accept, frozen_group


TOKEN = '9eb1dcda60165ae3'
ROOT = nav.ROOT
COMMON = Path('/mnt/workspace/Alpamayo/public/envs/alpasim-common')


def resume_expert():
    args = SimpleNamespace(shard=1, output=EXPERT_NAMES[2], arms=['expert'])
    certificate, roster, rows = frozen_group(args)
    root = ROOT / args.output
    retained = ready_episodes(ROOT, args.output, 'expert', roster, certificate)
    missing = set(roster).difference(retained)
    if missing not in ({TOKEN}, set()):
        raise ValueError(f'Expect just the signed one-episode expert recovery: {missing}')
    device, = os.environ['CUDA_VISIBLE_DEVICES'].split(',')

    def extended_timeout(command, **kwargs):
        kwargs['timeout'] = PAIR_TIMEOUT_SECONDS
        return subprocess.run(command, **kwargs)

    if missing:
        with patch.object(nav, 'subprocess', SimpleNamespace(run=extended_timeout, STDOUT=subprocess.STDOUT)):
            retained[TOKEN] = nav.settle(root, rows[TOKEN], 'expert', device, 16, False)
    paired = ready_episodes(LOCAL, LOCAL_NAMES[2], 'hard-behavior', roster, nav.sha(LOCAL/'freeze.json'))
    if any(retained[case]['observed']['first'] != paired[case]['observed']['first'] for case in roster):
        raise ValueError('The restored expert first observation differs from the actual source-frozen readout')
    accept(root, args, certificate, roster, [device])


def run_alpa(index, devices):
    import asyncio

    import alpa_16card_two_lane as alpa
    from alpa_two_lane_port_retry import PORT, PROOF
    from alpa_two_lane_recovery import validated_memory_query

    proof = alpa.read(PROOF)
    if (proof['status'] != 'EQUIVALENT_TWO_LANE_FASTER' or proof['physical_gpu_count'] != 16
            or proof['paired_scenes'] != 32 or len(devices) != 16 or len(set(devices)) != 16):
        raise ValueError('Only schedule the native AlpaSim workers after the same physical two-lane gate')
    minimum, maximum = map(int, Path('/proc/sys/net/ipv4/ip_local_port_range').read_text().split())
    ports = range(PORT, PORT + 30 * 16)
    if max(PORT, minimum) <= min(ports[-1], maximum):
        raise ValueError('The approved service ports overlap the actual ephemeral range')
    with ExitStack() as sockets:
        for port in ports:
            handle = sockets.enter_context(socket.socket(socket.AF_INET, socket.SOCK_STREAM))
            handle.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            handle.bind(('127.0.0.1', port))
    output = alpa.ROOT / f'two-lane-shard-interleave-{index:02}-v3'
    args = SimpleNamespace(mode='full', shard=index, shards=16, arms=list(alpa.ARM_NAMES))
    if (output / 'plan.json').exists():
        raise ValueError(f'An earlier AlpaSim job already claimed {output}')
    physical = list(range(1, 16)) * 2
    alpa.make_plan(output, args, [devices[position] for position in physical])
    with patch.object(subprocess, 'check_output', validated_memory_query):
        codes, wall, peak = alpa.cold_workers(output/'lane-workers', devices, physical, lambda rank: (output, rank), PORT, memcheck=True)
    alpa.write(output/'ranks.json', {'exit_codes': codes, 'devices': devices[1:], 'host': socket.gethostname(),
                                    'logical_lane_devices': physical, 'measured_wall_s': wall, 'peak_hbm_mib': peak[1:]})
    if any(codes):
        raise RuntimeError(f'AlpaSim worker failures in the full frozen shard: {codes}')
    data, _ = asyncio.run(alpa.gather([output], args.arms, full=False))
    alpa.write(output/'accepted.json', {'status': 'VERIFIED_REAL_ALPASIM_ROLLOUTS', 'mode': 'full', 'scenes': len(data),
          'arms': args.arms, 'devices': devices[1:], 'plan_sha256': alpa.sha(output/'plan.json'), 'two_lane_gate_sha256': alpa.sha(PROOF)})


def run(index):
    devices = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    cores = sorted(os.sched_getaffinity(0))
    if len(devices) != 16 or len(set(devices)) != 16 or not all(devices) or len(cores) < 40:
        raise ValueError('Expected the original full-node allocation and independent worker CPU ranges')
    env = {**os.environ, 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONNOUSERSITE': '1', 'OPENBLAS_NUM_THREADS': '1',
           'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
    native_env = dict(env, CUDA_VISIBLE_DEVICES=devices[0])
    common_lib = str(COMMON / 'lib/python3.12/site-packages/torch/lib')
    alpa_env = dict(env, LD_LIBRARY_PATH=':'.join(filter(None, (common_lib, env.get('LD_LIBRARY_PATH')))))
    children = [(sys.executable, 'expert', native_env, cores[:6]), (str(COMMON/'bin/python'), 'alpa', alpa_env, cores[6:])]
    with ThreadPoolExecutor(max_workers=2) as executor:
        jobs = [executor.submit(subprocess.run, ['taskset', '-c', ','.join(map(str, cpus)), executable, '-B', __file__, mode, str(index)],
                                env=variables, check=True) for executable, mode, variables, cpus in children]
        for job in jobs:
            job.result()


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('joint', 'expert', 'alpa'))
    parser.add_argument('shard', type=int, choices=range(1, 16))
    args = parser.parse_args()
    if args.mode == 'joint':
        run(args.shard)
    elif args.mode == 'expert':
        resume_expert()
    else:
        run_alpa(args.shard, os.environ['CUDA_VISIBLE_DEVICES'].split(','))
