"""Freeze, run and aggregate the 280 real matched G2 NavSafe event rollouts."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
from time import monotonic

import numpy as np

from navsafe_scene import CAMERAS, inventory
from policy import ARMS, HERE, RUNTIME, TASK, fingerprint, read, sha, weights

sys.path.append(str(HERE.parent))
from alpasim_contract import write
from navsafe_team_final import ENGINE, GATE, gate_tokens, scene_inventory


ROOT = RUNTIME / 'navsafe'


def check_inventory(row):
    camera = inventory(row['token'])
    return {'token': row['token'], 'native_camera_ids': {name: camera[name][1] for name in CAMERAS},
            'records': {name: len(camera[name][3]) for name in CAMERAS},
            'calibration': {name: camera[name][2] for name in CAMERAS}}


def freeze():
    rows, protocol = scene_inventory()
    with ThreadPoolExecutor(max_workers=8) as executor:
        cameras = list(executor.map(check_inventory, rows))
    sources = [*HERE.glob('navsafe*.py'), *HERE.glob('navsafe*.sh'), HERE / 'policy.py',
               ENGINE / 'NavSafe-infty/navsafe/render/ppu_experimental.py',
               ENGINE / 'NavSafe-infty/navsafe/evaluation/evaluator.py', ENGINE / 'classify_event_outcome.py']
    data = {'rows': rows, 'team': protocol, 'gate_tokens': gate_tokens(rows), 'cameras': cameras,
            'frozen_weights': weights(), 'sources_sha256': {str(path): sha(path) for path in sorted(sources)},
            'simulator': {'render_backend': 'team experimental PPU gsplat with scene-native camera calibrations',
                          'camera_f0_size': [1920, 1080], 'camera_observation': [*CAMERAS, 'front-tele calibrated crop'],
                          'seed': 0, 'time_limit_s': 120, 'simulation_rate_hz': 10, 'controller': 'lqr',
                          'ego_replay_frames': 8, 'replan_rate_frames': 5}}
    destination = ROOT / 'freeze.json'
    if destination.is_file() and read(destination) != data:
        raise ValueError('Existing NavSafe run has different frozen sources')
    write(destination, data)


def actions(out, engineering):
    original = out / 'plan_records.json'
    records = read(original)
    plan_rows = [row for row in records['predictions'] if row.get('selected_ego')]
    proof, previous = [], -1
    with (out / 'policy.jsonl').open() as stream:
        for line, delivered in zip(stream, plan_rows, strict=True):
            row = json.loads(line)
            action = np.asarray(row['trajectory'], dtype=np.float32)
            if (action.shape != (8, 3) or not np.isfinite(action).all() or row['frame'] != delivered['frame']
                    or row['frame'] <= previous or row['seed'] != 0 or row['plan_sha256'] != fingerprint(action)
                    or not np.allclose(action[:, [1, 0]], delivered['selected_ego'], atol=.00006, rtol=0)):
                raise ValueError(f'Evaluator plan disagrees with frozen model output: {out}/{row["frame"]}')
            if row['frame'] <= 8:
                obs = row['observation']
                if len(obs['capture_sha256']) != 22 or set(obs['camera_slots']) != {0, 1, 2, 3, 5, 6} or max(obs['capture_offsets_us']) > 0:
                    raise ValueError(f'No matched six-slot causal trace: {out}')
                proof.append({'frame': row['frame'], **obs})
            previous = row['frame']
    if (records['handoff_frame'] != 8 or [item['frame'] for item in proof] != [0, 5, 8]
            or not any(not row['is_warmup'] for row in plan_rows)
            or not any(row['frame'] >= 8 for row in records['executed']) or (engineering and previous <= 8)):
        raise ValueError(f'Incomplete pre-control pair or missing closed-loop replans: {out}')
    return {'first': proof, 'plan_sha256': sha(original), 'decisions': len(plan_rows),
            'trace_sha256': sha(out / 'policy.jsonl'), 'engineering': engineering}


def settle(root, row, arm, device, slot, engineering):
    folder = root / 'episodes' / row['token'] / arm
    folder.mkdir(parents=True, exist_ok=True)
    done = folder / 'accepted.json'
    if done.exists():
        result = read(done)
        retained = Path(result['run'])
        if (result['token'], result['arm'], result['freeze_sha256']) != (row['token'], arm, sha(ROOT / 'freeze.json')):
            raise ValueError(f'Existing episode does not bind the frozen run: {done}')
        if result['observed'] != actions(retained, engineering):
            raise ValueError(f'Previously accepted native action trace changed: {retained}')
        return result
    attempt = folder / f'attempt-{len(list(folder.glob("attempt-*"))):02}'
    attempt.mkdir(exist_ok=False)
    start = monotonic()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=device, EDGE_NAVSAFE_CACHE=str(root / 'cache' / f'rank-{slot:02}'),
               NAVSAFE_PPU_SCENE=row['token'], EDGE_NAVSAFE_ENGINEERING='1' if engineering else '0')
    command = [HERE / 'navsafe.sh', row['token'], attempt, arm, '--frames', '22' if engineering else '1200']
    with (attempt / 'run.log').open('x') as log:
        result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=3600)
    if result.returncode:
        raise RuntimeError(f'Simulator exit {result.returncode}. See {attempt / "run.log"}')
    observed = actions(attempt, engineering)
    metric = attempt / 'navsafe_metrics.json'
    if engineering:
        status, score, success, termination, metric_hash = 'ENGINEERING', None, None, None, None
    elif metric.is_file():
        native = read(metric)
        score = native['metrics']['driving_score']
        termination = native['termination']['reason']
        success = native['metrics']['success']
        if (native['status'] != 'scored' or native['scenario']['token'] != row['token'] or termination in ('infra_failure', 'trace_exhausted')
                or not math.isfinite(score) or not 0 <= score <= 100):
            raise ValueError(f'Invalid native event score at {metric}')
        status, metric_hash = 'SCORED', sha(metric)
    else:
        sys.path.append(str(ENGINE))
        from classify_event_outcome import classify

        native = classify({'state': 'FAILED_OR_UNVALIDATED', 'exit_code': 0, 'output': str(attempt)})
        if native['state'] != 'UNSCORABLE_EVENT_NOT_MET':
            raise ValueError(f'No native score or verified event exclusion for {attempt}')
        status, score, success, termination, metric_hash = native['state'], None, False, native['termination'], sha(attempt / 'event_outcome.json')
    result = {'token': row['token'], 'arm': arm, 'state': status, 'score': score, 'metric_sha256': metric_hash,
              'success': success, 'reason': termination, 'observed': observed, 'run': str(attempt),
              'freeze_sha256': sha(ROOT / 'freeze.json'), 'device': device, 'elapsed_s': monotonic()-start}
    write(done, result)
    print(f'{row["token"]} {arm} {status} {result["elapsed_s"]:.1f}s', flush=True)
    return result


def run_lane(slot, device, rows, arms, root, engineering):
    for row in rows:
        first = None
        for arm in arms:
            result = settle(root, row, arm, device, slot, engineering)
            if first is not None and first != result['observed']['first']:
                raise ValueError(f'Pre-control observations differ at {row["token"]}/{arm}')
            first = result['observed']['first']


def run(args):
    lock = read(ROOT / 'freeze.json')
    if any(sha(path) != digest for path, digest in lock['sources_sha256'].items()) or weights() != lock['frozen_weights']:
        raise ValueError('Frozen policy or renderer source binding changed')
    gate = set(lock['gate_tokens'])
    engineering = args.mode == 'engineering'
    if engineering:
        chosen = {args.token} if args.token else {GATE[0]}
    elif args.mode == 'gate':
        chosen = gate
    else:
        others = sorted(row['token'] for row in lock['rows'] if row['token'] not in gate)
        chosen = set(others[args.shard::args.shards])
    rows = [row for row in lock['rows'] if row['token'] in chosen]
    if len(rows) != len(chosen):
        raise ValueError('Unknown fixed NavSafe scene')
    devices = os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')
    expected = 1 if engineering else 16
    if len(devices) != expected or len(set(devices)) != expected or not all(devices):
        raise ValueError(f'Expected {expected} authorized distinct PPU devices')
    root = ROOT / args.name
    root.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=len(devices)) as executor:
        work = [executor.submit(run_lane, slot, device, rows[slot::len(devices)], args.arms, root, engineering)
                for slot, device in enumerate(devices)]
        for job in work:
            job.result()
    write(root / 'accepted.json', {'status': 'VERIFIED_REAL_NAVSAFE_ROLLOUTS', 'mode': args.mode, 'arms': args.arms,
                                   'scenes': sorted(chosen), 'devices': devices, 'hostname': socket.gethostname(),
                                   'freeze_sha256': sha(ROOT / 'freeze.json')})


def aggregate(args):
    source = read(ROOT / 'freeze.json')
    data = {}
    for name in args.batches:
        path = ROOT / name
        receipt = read(path / 'accepted.json')
        if (receipt['status'], receipt['freeze_sha256']) != (
                'VERIFIED_REAL_NAVSAFE_ROLLOUTS', sha(ROOT / 'freeze.json')) or receipt['mode'] == 'engineering':
            raise ValueError(f'Unaccepted hardware gate or shard {path}')
        for token in receipt['scenes']:
            merged = data.setdefault(token, {})
            for arm in set(args.arms).intersection(receipt['arms']):
                if arm in merged:
                    raise ValueError(f'Duplicate native NavSafe policy/scene result {token}/{arm}')
                event = read(path / 'episodes' / token / arm / 'accepted.json')
                attempt = Path(event['run'])
                filename = 'navsafe_metrics.json' if event['state'] == 'SCORED' else 'event_outcome.json'
                if (event['token'], event['arm']) != (token, arm) or sha(attempt / filename) != event['metric_sha256'] or actions(attempt, False) != event['observed']:
                    raise ValueError(f'Official event result or action trace was modified: {token}/{arm}')
                merged[arm] = event
    if set(data) != {row['token'] for row in source['rows']} or len(data) != 280:
        raise ValueError(f'Expected the entire 280-scene matched cohort, found {len(data)}')
    for token, episodes in data.items():
        if set(episodes) != set(args.arms):
            raise ValueError(f'Missing a requested policy outcome at {token}')
        first = [row['observed']['first'] for row in episodes.values()]
        if any(value != first[0] for value in first):
            raise ValueError(f'First observations are unequal across NavSafe policies: {token}')
    summary = {}
    for arm in args.arms:
        episodes = [values[arm] for values in data.values()]
        valid = [item['score'] for item in episodes if item['state'] == 'SCORED']
        summary[arm] = {'score': float(np.mean(valid)), 'valid': len(valid), 'unscorable': len(episodes)-len(valid),
                        'successes': sum(item['success'] for item in episodes), 'termination': dict(Counter(item['reason'] for item in episodes))}
    paired = {}
    groups = {row['token']: row['source_recording'] for row in source['rows']}
    for arm in args.arms[1:]:
        common = [token for token, values in data.items() if all(values[policy]['state'] == 'SCORED' for policy in (args.arms[0], arm))]
        delta = np.array([data[token][args.arms[0]]['score']-data[token][arm]['score'] for token in common])
        unique, index = np.unique([groups[token] for token in common], return_inverse=True)
        draws = np.random.default_rng(270911).multinomial(len(unique), np.full(len(unique), 1/len(unique)), size=10000)
        bootstrap = draws @ np.bincount(index, weights=delta) / (draws @ np.bincount(index))
        paired[arm] = {'paired_scenes': len(common), 'recordings': len(unique), 'delta': float(delta.mean()),
                       'recording_bootstrap_ci95': np.quantile(bootstrap, [.025,.975]).tolist()}
    path = ROOT / args.name
    path.mkdir(exist_ok=False)
    with (path / 'paired-scenes.csv').open('w') as stream:
        writer = csv.writer(stream)
        writer.writerow(['token', *args.arms])
        writer.writerows([token, *(data[token][arm]['score'] for arm in args.arms)] for token in sorted(data))
    write(path / 'complete.json', {'status': 'NAVSAFE_280_MATCHED_G2_PPU_COMPLETE', 'scenes': len(data), 'seed': 0,
                                   'native': summary, 'main_minus': paired, 'freeze_sha256': sha(ROOT / 'freeze.json'),
                                   'paired_scenes_sha256': sha(path / 'paired-scenes.csv')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze', 'engineering', 'gate', 'full', 'aggregate'))
    parser.add_argument('name', nargs='?')
    parser.add_argument('--token')
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--arms', choices=ARMS, nargs='+', default=list(ARMS))
    parser.add_argument('--batches', nargs='+')
    args = parser.parse_args()
    if args.mode == 'freeze':
        freeze()
        return
    if not args.name or Path(args.name).name != args.name or not 0 <= args.shard < args.shards:
        parser.error('Need a task-local name and valid shard identity')
    if args.mode == 'aggregate':
        aggregate(args)
    else:
        run(args)


if __name__ == '__main__':
    main()
