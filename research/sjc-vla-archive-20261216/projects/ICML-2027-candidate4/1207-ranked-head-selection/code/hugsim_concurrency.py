"""Compare one and four HUGSIM processes on the same physical DSW card."""

from datetime import datetime, timezone
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
from time import monotonic

import numpy as np
import torch

from hug_heads import HOME, hug
from pipeline import write


ROOT = HOME / 'results/hugsim/concurrency'
METRICS = ('hdscore', 'rc', 'nc', 'dac', 'ttc', 'c', 'pdms')


def selection():
    arm = 'selection-' + hug.read(HOME / 'results/selected.json')['name']
    return arm, HOME / 'results/hugsim' / arm / 'full'


def prepare():
    arm, official = selection()
    rows = hug.cases(hug.read(official / 'protocol.json'))
    grouped = {}
    for row in rows:
        receipt = hug.read(hug.simulator_run.scene_folder(official, arm, row) / 'accepted.json')
        grouped.setdefault(row['scenario_id'].split('/')[0], []).append((receipt['frames'], row['scenario_id']))
    chosen = []
    for dataset, candidates in sorted(grouped.items()):
        for length in (45, 100):
            frames, key = min((pair for pair in candidates if pair[1] not in chosen),
                              key=lambda pair: (abs(pair[0] - length), pair[1]))
            chosen.append(key)
    if len(chosen) != 8:
        raise ValueError('Expected two deterministic cases from each of four datasets')
    protocol = hug.read(official / 'protocol.json')
    protocol.update(num_scenarios=len(chosen), gate_cases=None, concurrency_cases=chosen)
    for lanes in (1, 4):
        target = ROOT / str(lanes)
        target.mkdir(parents=True, exist_ok=True)
        maps = target / 'map-cache'
        if not maps.exists():
            maps.symlink_to(official / 'map-cache', target_is_directory=True)
        hug.write_once(target / 'protocol.json', protocol)
    return arm


def worker(lanes, rank, root):
    native = hug.simulator_run

    def cases(protocol):
        by_key = {row['scenario_id']: row for row in hug.cases(dict(protocol, num_scenarios=436))}
        return [by_key[key] for key in protocol['concurrency_cases']]

    native.case_rows = cases
    native.verify_trace = hug.verify
    native.worker(root, rank, lanes)


def launch(arm, lanes, root):
    measured = root / 'run.json'
    if measured.is_file():
        return hug.read(measured)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES', '0'),
               LD_LIBRARY_PATH=str(hug.GL) + ':' + os.environ.get('LD_LIBRARY_PATH', ''),
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    started = monotonic()
    pending = []
    try:
        for rank in range(lanes):
            with (root / f'rank-{rank:02}.log').open('a') as log:
                args = [sys.executable, '-Bu', __file__, 'worker', str(lanes), str(rank), str(root)]
                pending.append(subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, env=env))
        for process in pending:
            if process.wait():
                raise RuntimeError(f'HUGSIM {lanes}-process execution failed, see {root}')
    finally:
        for process in pending:
            if process.poll() is None:
                process.terminate()
        for process in pending:
            process.wait()
    cards = {hug.read(root / f'worker-{rank:03}' / f'{arm}.device.json')['uuid'] for rank in range(lanes)}
    if len(cards) != 1:
        raise ValueError('Expected one physical card for all processes')
    result = {'physical_device': cards.pop(), 'processes': lanes, 'seconds': monotonic() - started}
    write(measured, result)
    return result


def max_diff(left, right):
    return float(np.max(np.abs(np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64))))


def compare(arm):
    keys = hug.read(ROOT / '1/protocol.json')['concurrency_cases']
    results = {}
    for key in keys:
        trial = [ROOT / str(n) / 'episodes' / arm / key for n in (1, 4)]
        native = [hug.read(path / 'COMPLETE.json') for path in trial]
        official = [record['raw_official_scores'] for record in native]
        traces = [hug.read(path / 'EDGE_TRACE.json') for path in trial]
        accepted = [hug.read(path / 'accepted.json') for path in trial]
        plans = [[step['native_plan'] for step in trace['steps']] for trace in traces]
        ego = [[act['ego_box'] for act in trace['applied']] for trace in traces]
        actions = [[[act['acc'], act['steer_rate']] for act in trace['applied']] for trace in traces]
        frames = [record['frames'] for record in native]
        prefix = min(frames)
        results[key] = {'frames': frames, 'same_first_condition': accepted[0]['first'] == accepted[1]['first'],
                        'same_trace': accepted[0]['trace_sha256'] == accepted[1]['trace_sha256'],
                        'same_terminal': native[0]['terminal'] == native[1]['terminal'],
                        'same_raw_scores': official[0] == official[1], 'official_scores': official,
                        'max_plan_difference': max_diff(*(seq[:prefix] for seq in plans)),
                        'max_ego_box_difference': max_diff(*(seq[:prefix] for seq in ego)),
                        'max_action_difference': max_diff(*(seq[:prefix] for seq in actions))}
    return results


def main():
    if torch.cuda.device_count() != 1:
        raise ValueError('Run this validation on the single DSW PPU')
    arm = prepare()
    timing = [launch(arm, lanes, ROOT / str(lanes)) for lanes in (1, 4)]
    if timing[0]['physical_device'] != timing[1]['physical_device']:
        raise ValueError('Concurrency changed the physical card')
    scenes = compare(arm)
    scores = [{metric:mean(row['official_scores'][i][metric] for row in scenes.values()) for metric in METRICS}
              for i in (0, 1)]
    write(ROOT / 'complete.json', {'configuration': arm, 'timing': timing, 'scores': scores,
          'scenes': scenes, 'utc': datetime.now(timezone.utc).isoformat()})
    print(ROOT / 'complete.json', flush=True)


def repeat_single():
    arm, _ = selection()
    root = ROOT / 'repeat-1'
    root.mkdir(parents=True, exist_ok=True)
    maps = root / 'map-cache'
    if not maps.exists():
        maps.symlink_to(ROOT / '1/map-cache', target_is_directory=True)
    protocol = hug.read(ROOT / '1/protocol.json')
    cases = protocol['concurrency_cases'][:2]
    hug.write_once(root / 'protocol.json', dict(protocol, num_scenarios=len(cases), concurrency_cases=cases))
    timing = launch(arm, 1, root)
    if timing['physical_device'] != hug.read(ROOT / '1/run.json')['physical_device']:
        raise ValueError('The sequential repeat changed the physical card')
    details = {}
    for case in cases:
        item = Path('episodes') / arm / case
        versions = [ROOT / key / item for key in ('1', '4', 'repeat-1')]
        receipts = [hug.read(path / 'accepted.json') for path in versions]
        results = [hug.read(path / 'COMPLETE.json') for path in versions]
        details[case] = {'frames': [row['frames'] for row in receipts],
                         'same_first_condition': receipts[0]['first'] == receipts[2]['first'],
                         'same_single_trace': receipts[0]['trace_sha256'] == receipts[2]['trace_sha256'],
                         'hdscore': [row['raw_official_scores']['hdscore'] for row in results]}
    write(root / 'complete.json', {'columns': ['1', '4', 'repeat-1'], 'scenes': details})
    print(root / 'complete.json', flush=True)


if __name__ == '__main__':
    if len(sys.argv) == 1:
        main()
    elif sys.argv[1] == 'repeat-single':
        repeat_single()
    else:
        worker(int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]))
