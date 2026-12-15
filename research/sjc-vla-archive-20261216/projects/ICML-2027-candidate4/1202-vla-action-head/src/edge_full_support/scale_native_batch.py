"""Evaluate independent full-A native parts concurrently within one DLC CPU slot."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import socket
import subprocess
import sys
from time import monotonic

import numpy as np

from scale_data import NAMES, ROOT, part, read, sha, write


def parse(value):
    index, protocol = value.split(':', maxsplit=1)
    if int(index) not in range(16) or protocol not in ('v1', 'v2'):
        raise argparse.ArgumentTypeError('Expected source shard 0..15 and v1 or v2')
    return int(index), protocol


def verified(index, protocol):
    folder = part(index)
    raw = read(folder / 'complete.json')
    menu = read(folder / 'native-menu.json')
    output = folder / ('native-' + protocol)
    receipt = output / 'complete.json'
    info = read(receipt)
    if (info['split'] != 'TRAIN' or info['protocol'] != protocol or info['input_sha256'] != menu['sha256']
            or menu['capture_sha256'] != sha(folder / 'complete.json') or raw['rows'] != menu['rows']
            or info['scenes'] != raw['rows'] or info['verified'] != raw['rows'] or info['candidates_per_scene'] != 64
            or max(info['max_error_by_metric'].values()) >= 1e-6
            or any(sha(output / name) != expected for name, expected in info['files_sha256'].items())):
        raise ValueError(f'Native part {index} {protocol} failed row, immutable file or official singleton binding')
    with np.load(folder / 'actions.npz', allow_pickle=False) as actions:
        if (not np.array_equal(np.load(output / 'tokens.npy', allow_pickle=False), actions['tokens'])
                or not np.array_equal(np.load(output / 'candidate_ids.npy', allow_pickle=False),
                                      np.broadcast_to(NAMES, (raw['rows'], len(NAMES))))):
            raise ValueError(f'Native part {index} {protocol} moved physical slot or token identities')
    return dict(rows=info['scenes'], time=info['elapsed_s'], worst_native_error=max(info['max_error_by_metric'].values()),
                actual_actions=info['scenes'] * 64, receipt_sha256=sha(receipt))


def run(pairs, lanes):
    work = os.environ['COMPUTE_POOL_TASK']
    node = socket.gethostname()
    if (node != os.environ['COMPUTE_POOL_NODE']
            or node not in ('dlch36bkb1sl1c3u-master-0','dlc1y655hnd6ohva-master-0')):
        raise RuntimeError('Native full-A groups are bound to the two admitted DLCs')
    if not pairs or len(set(pairs)) != len(pairs):
        raise ValueError('Each native part and protocol requires a unique task owner')
    cores = sorted(os.sched_getaffinity(0))
    lane_cpus = [cores[i::lanes] for i in range(lanes)]
    if min(map(len, lane_cpus)) < 35:
        raise ValueError('Use at least 35 pinned cores per independent native scoring lane')
    staged = [[] for _ in lane_cpus]
    load = [0] * len(staged)
    # The accepted 5,120-scene FIT replay measured v2 at about twice the cost of v1.
    for index, protocol in sorted(pairs, key=lambda item: (item[1] != 'v2', item[0])):
        lane = min(range(len(load)), key=load.__getitem__)
        staged[lane].append((index, protocol))
        load[lane] += 2 if protocol == 'v2' else 1
    folder = ROOT / 'work' / work
    folder.mkdir(exist_ok=True, parents=True)
    origin = Path(__file__).with_name('scale_data.py')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    start = monotonic()

    def score(item):
        independent, assigned = item
        workers = len(assigned)-2
        mask = ','.join(map(str, assigned))
        results = {}
        for index, version in independent:
            with (folder / f'part-{index:02d}-{version}.log').open('a') as log:
                subprocess.run(['taskset', '-c', mask, sys.executable, '-Bu', str(origin), version,
                                '--part', str(index), '--workers', str(workers)],
                               stdout=log, stderr=subprocess.STDOUT, cwd=origin.parents[2], env=env, check=True)
            name = f'{index:02d}.{version}'
            results[name] = dict(**verified(index, version), workers=workers)
            print(name, results[name], flush=True)
        return results

    with ThreadPoolExecutor(max_workers=lanes) as workers:
        results = {key: val for lane in workers.map(score, zip(staged, lane_cpus, strict=True)) for key, val in lane.items()}
    extent = sum(v['actual_actions'] for v in results.values())
    elapsed = monotonic() - start
    write(folder / 'complete.json', dict(status='FULL_A_NATIVE_DLC_GROUP_ACCEPTED', node=node,
          cpus=len(cores), concurrent_lanes=lanes, seconds=elapsed, actions=extent, native=results,
          actions_per_second=extent/elapsed))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lanes', type=int, choices=(2,3), required=True)
    parser.add_argument('--work', type=parse, nargs='+', required=True)
    args = parser.parse_args()
    run(args.work, args.lanes)
