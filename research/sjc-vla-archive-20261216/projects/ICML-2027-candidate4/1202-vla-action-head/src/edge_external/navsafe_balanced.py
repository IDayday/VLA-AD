"""Assign NavSafe rollout work by source episode length, keeping all frozen cases and policies."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import heapq
import os
from pathlib import Path
from queue import Empty, Queue
import socket

from navsafe_runner import ROOT, GATE, read, settle, sha, weights, write
from policy import ARMS, TASK


ORIGINAL = TASK / 'runtime/navsafe_senior_ppu/runs/formal-s0-v1/episodes'
FORECAST = ROOT / 'balanced-schedule.json'


def distribute(tokens, costs, bins):
    """Schedule long replays first while filling the least occupied eligible batch."""
    completed = [[] for _ in range(bins)]
    predicted = [0.] * bins
    ceiling = (len(tokens) + bins - 1)//bins
    for token in sorted(tokens, key=lambda token: (-costs[token], token)):
        target = min((i for i in range(bins) if len(completed[i]) < ceiling), key=lambda i: (predicted[i], i))
        predicted[target] += costs[token]
        completed[target].append(token)
    return completed


def estimated_tail(groups, costs):
    pool = [0.] * 16
    for token in groups:
        heapq.heapreplace(pool, pool[0] + costs[token])
    return max(pool)


def freeze():
    lock = read(ROOT / 'freeze.json')
    history = {row['token']: ORIGINAL / row['token'] / 'il-base' / 'accepted.json' for row in lock['rows']}
    frames = {}
    for token, path in history.items():
        episode = read(path)
        if episode['state'] != 'PASS_SCORED_EXPERIMENTAL_PPU' or episode['frames'] <= 0:
            raise ValueError(f'Expected an accepted historical scenario duration at {path}')
        frames[token] = episode['frames']
    cases = sorted(set(frames).difference(lock['gate_tokens']))
    costs = {token: 2*(93.+3.6*n) for token,n in frames.items()}
    scenarios = {}
    for partitions in (4, 8):
        groups = distribute(cases, costs, partitions)
        runtime = [estimated_tail(g, costs) for g in groups]
        scenarios[str(partitions)] = {'shards': groups, 'seconds_per_shard': runtime,
                                      'two_node_tail_hours_without_gate': max(sum(runtime[:partitions//2]), sum(runtime[partitions//2:]))/3600}
    data = {'status': 'DURATION_BALANCED_ALL_264_EXTRA_SCENES', 'phase_freeze_sha256': sha(ROOT/'freeze.json'),
            'source': 'wall-clock cost proxy from historical native traffic episode lengths; no scores used',
            'planning_only_reference_warm_setup_s': 93., 'planning_only_frame_wall_s': 3.6,
            'scene_history_length_frames': frames, 'layouts': scenarios,
            'gate_tail_hours': estimated_tail(sorted(lock['gate_tokens'], key=lambda token: (-costs[token], token)), costs)/3600}
    if FORECAST.is_file() and read(FORECAST) != data:
        raise ValueError('The frozen task scheduling inputs have changed')
    write(FORECAST, data)
    return data


def run_lane(work, slot, device, arm_names, root):
    while True:
        try:
            row = work.get_nowait()
        except Empty:
            return
        earlier = None
        for arm in arm_names:
            observed = settle(root, row, arm, device, slot, False)['observed']['first']
            if earlier is not None and observed != earlier:
                raise ValueError(f'Unequal causal initial observations in balanced shard for {row["token"]}')
            earlier = observed


def launch(args):
    lock = read(ROOT / 'freeze.json')
    schedule = read(FORECAST)
    reference = sha(ROOT / 'freeze.json')
    if (schedule['phase_freeze_sha256'] != reference or any(sha(p) != d for p,d in lock['sources_sha256'].items())
            or weights() != lock['frozen_weights']):
        raise ValueError('Scene and policy freeze changed since the balanced schedule')
    tokens = schedule['layouts'][str(args.shards)]['shards'][args.shard]
    manifest = {row['token']: row for row in lock['rows']}
    devices = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    if len(devices) != 16 or len(set(devices)) != 16 or not all(devices):
        raise ValueError('Expected the 16 physical devices assigned by the project queue')
    work = Queue()
    for token in tokens:
        work.put_nowait(manifest[token])
    root = ROOT / args.output
    root.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=16) as executor:
        results = [executor.submit(run_lane, work, slot, device, args.arms, root) for slot,device in enumerate(devices)]
        for result in results:
            result.result()
    write(root / 'accepted.json', {'status': 'VERIFIED_REAL_NAVSAFE_ROLLOUTS', 'mode': 'full', 'arms': args.arms,
                                   'scenes': sorted(tokens), 'devices': devices, 'hostname': socket.gethostname(),
                                   'freeze_sha256': reference, 'schedule_sha256': sha(FORECAST)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method', choices=('freeze','launch'))
    parser.add_argument('output', nargs='?')
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, choices=(4,8), default=4)
    parser.add_argument('--arms', choices=ARMS, nargs='+', default=list(ARMS[:2]))
    args = parser.parse_args()
    if args.method == 'freeze':
        for k,g in freeze()['layouts'].items():
            print(k,round(g['two_node_tail_hours_without_gate'],2))
    elif args.output and Path(args.output).name == args.output and 0 <= args.shard < args.shards:
        launch(args)
    else:
        parser.error('Choose a local output name and valid shard index')
