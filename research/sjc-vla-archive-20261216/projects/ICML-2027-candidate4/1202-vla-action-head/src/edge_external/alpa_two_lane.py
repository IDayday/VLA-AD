"""Bounded same-card test of live six-camera AlpaSim numerical equivalence."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from time import monotonic, sleep

import polars as pl
import yaml


HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]
sys.path.append(str(HERE.parent))
from alpasim_contract import read, write
from alpasim_parallel_trace import canonical, requested_length, rows

ROOT = TASK / 'runtime/edge-external/alpasim'
ARM_NAMES = ('native-soft-mix', 'winner')
MIXED_WITNESS = 'clipgt-5d794411-c055-43a0-8f33-0118cbb902e5'
FIELDS = ('driver_camera_image', 'driver_return', 'controller_request', 'controller_return', 'physics_request', 'physics_return', 'actor_poses')


def receipt(arm_root):
    source, = (arm_root / 'receipts').glob('*.json')
    record = read(source)
    if not record['success']:
        raise ValueError(f'Native rollout failed: {source}')
    return record


def streams(record):
    values = defaultdict(list)
    path = Path(record['rollout_directory']) / 'rollout.asl'
    for name, entry in rows(path):
        if name not in FIELDS:
            continue
        message = getattr(entry, name)
        if name == 'driver_camera_image':
            image = message.camera_image
            key = (image.logical_id, image.frame_end_us)
            item = [*key, hashlib.sha256(image.image_bytes).hexdigest()]
        else:
            payload = canonical(name, message, record['rollout_uuid'])
            item = hashlib.sha256(payload).hexdigest()
        values[name].append(item)
    values['driver_camera_image'].sort()
    return values


def native_metrics(record):
    folder = Path(record['rollout_directory'])
    fields = pl.read_parquet(folder / 'metrics.parquet')
    return fields.drop([name for name in ('rollout_id', 'run_name', 'run_uuid') if name in fields.columns])


def policy_trace(arm_root, record):
    path = arm_root / 'input_trace' / f"{record['rollout_uuid']}.jsonl"
    return [{k: v for k, v in json.loads(line).items() if k != 'elapsed_s'} for line in path.read_text().splitlines()]


def serial_root(out, arm, mixed, full):
    if full:
        return out / f'serial-{arm}'
    if mixed and arm == 'winner':
        return out / 'serial-witness'
    return ROOT / 'dsw-v2'


def inspect(out, mixed=False, full=False):
    arms = {}
    for arm in ARM_NAMES:
        base = serial_root(out, arm, mixed, full)
        a = base / 'rank-00' / arm
        b = out / arm / 'rank-00' / arm
        before, after = receipt(a), receipt(b)
        if before['clip_id'] != after['clip_id'] or before['seed'] != after['seed']:
            raise ValueError('Comparison inputs changed between serial and loaded runs')
        settings = [yaml.safe_load((path / 'user-config.yaml').read_text())['simulation_config'] for path in (a,b)]
        if any(config['n_sim_steps'] != (199 if full else 35) for config in settings):
            raise ValueError('The compared settings do not match the requested duration')
        timing = [requested_length(Path(row['rollout_directory'])/'rollout.asl') for row in (before,after)]
        if timing[0] != timing[1] or timing[0]['dt_us'] != 100_000:
            raise ValueError('Sequential and parallel logs span different native time windows')
        initial, loaded = streams(before), streams(after)
        native_input = policy_trace(a, before)
        contention = policy_trace(b, after)
        outliers = {}
        for name in FIELDS:
            x, y = initial[name], loaded[name]
            if x == y:
                continue
            k = next((k for k, pair in enumerate(zip(x, y)) if pair[0] != pair[1]), min(len(x),len(y)))
            outliers[name] = {'before_length': len(x), 'after_length': len(y), 'first_difference': k,
                              'before': x[k] if k < len(x) else None, 'after': y[k] if k < len(y) else None}
        arms[arm] = {'source_clip': before['clip_id'], 'same_first_input': native_input[0]['observation'] == contention[0]['observation'],
                     'native_time_window': timing[0], 'decisions_per_rollout': len(native_input),
                     'same_policy_outputs': native_input == contention, 'native_evaluator_rows_equal': native_metrics(before).equals(native_metrics(after)),
                     'native_stream_differences': outliers, 'sequential_rollout_s': before['seconds'],
                     'concurrent_rollout_s': after['seconds']}
    return arms


def score(out, mixed, full=False):
    from alpa_runner import prior_stack

    prior_stack()
    from aggregate_campaign import aggregate

    names = ('Scene Score (0-1)', 'At-fault Incident Distance (km)', 'rollouts_with_at_fault_incident',
             'observed_distance_km_all_repetitions')
    source_scores, loaded_scores = {}, {}
    for arm in ARM_NAMES:
        serial = serial_root(out, arm, mixed, full)
        paths = ((serial / 'rank-00' / arm, 'sequential', source_scores),
                 (out / arm / 'rank-00' / arm, 'parallel', loaded_scores))
        for path, mode, results in paths:
            destination = out / 'official-evaluator' / mode / arm
            kept = destination / 'dual-metrics.json'
            data = read(kept) if kept.is_file() else aggregate([receipt(path)], destination, path / 'eval-config.yaml')
            results[arm] = {k: data[k] for k in names}
    comparison = inspect(out, mixed, full)
    same_scores = source_scores == loaded_scores
    same_native = all(row['same_first_input'] and row['same_policy_outputs'] and row['native_evaluator_rows_equal']
                      and not row['native_stream_differences'] for row in comparison.values())
    state = 'two_lane_equivalence_passed' if same_scores and same_native else 'two_lane_numerical_difference'
    write(out / 'official-evaluator-comparison.json', {'status': state, 'same_native': same_native,
           'matches_all_native_score_fields': same_scores, 'mixed_scenes': mixed, 'full_steps': full, 'native_comparison': comparison,
           'native_evaluator_scores': {'sequential': source_scores, 'parallel': loaded_scores}})


def stop(children):
    for child in children:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
    for child in children:
        try:
            child.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()


def start_worker(destination, base, arm, cache, port):
    compilers = destination / 'rank-00/cache/qwen/tmp/.slangtorch_cache'
    shutil.copytree(cache, compilers)
    write(destination / 'plan.json', {**base, 'arms': [arm]})
    with (destination / 'rank-00/supervisor.log').open('x') as log:
        return subprocess.Popen([HERE / 'alpa.sh', 'worker', destination, '--rank', '0', '--port', str(port)],
                                stdout=log, stderr=subprocess.STDOUT, env={**os.environ, 'CUDA_VISIBLE_DEVICES': '0'},
                                start_new_session=True)


def mixed_plan(base):
    from alpa_runner import frozen_hoods, population

    current = [{'clip_id': MIXED_WITNESS, 'seed': base['seed']}]
    hood, receipts = frozen_hoods(current)
    return {**base, 'cases': current, 'hoods': hood, 'hood_source_hashes': receipts,
            'scenes': {MIXED_WITNESS: population()[MIXED_WITNESS]}}


def run(out, mixed, full):
    source = ROOT / 'dsw-v2'
    base = read(source / 'plan.json')
    cache = source / 'rank-00/cache/qwen/tmp/.slangtorch_cache'
    out.mkdir(parents=True, exist_ok=False)
    children, peak = [], 0
    try:
        plans = dict.fromkeys(ARM_NAMES, base)
        serial_wall = {}
        if mixed:
            plans['winner'] = mixed_plan(base)
        if full:
            plans = {arm: {k:v for k,v in plan.items() if k != 'smoke_steps'} for arm,plan in plans.items()}
            for plan in plans.values():
                plan['mode'] = 'full-equality-test'
            if len({row['uuid'] for plan in plans.values() for row in plan['scenes'].values()}) != 2:
                raise ValueError('Two distinct native scene reconstructions are required')
            for index, arm in enumerate(ARM_NAMES):
                begin = monotonic()
                reference = start_worker(serial_root(out, arm, mixed, full), plans[arm], arm, cache, 31380+16*index)
                children.append(reference)
                if reference.wait(timeout=900):
                    raise RuntimeError(f'Independent native closed loop failed for {arm}')
                serial_wall[arm] = monotonic()-begin
                children.clear()
            write(out / 'serial-ready.json', {'per_arm_end_to_end_s':serial_wall, 'total_s':sum(serial_wall.values())})
        elif mixed:
            reference = start_worker(out / 'serial-witness', plans['winner'], 'winner', cache, 31380)
            children.append(reference)
            if reference.wait(timeout=360):
                raise RuntimeError('Independent historical scene failed the live single-flow reference')
            children.clear()
        start = monotonic()
        for index, arm in enumerate(ARM_NAMES):
            destination = out / arm
            children.append(start_worker(destination, plans[arm], arm, cache, 31340 + 16*index))
        while any(child.poll() is None for child in children):
            sample = subprocess.check_output(['nvidia-smi', '--id=0', '--query-gpu=memory.used,memory.total', '--format=csv,noheader,nounits'], text=True, timeout=10)
            used, capacity = map(int, sample.strip().split(','))
            peak = max(peak, used)
            if capacity - used < 10_240 or monotonic()-start > (900 if full else 400):
                raise RuntimeError(f'Bounded same-card probe stopped at {monotonic()-start:.1f}s and {used} MiB')
            sleep(5)
        statuses = [child.wait() for child in children]
        if statuses != [0, 0]:
            raise RuntimeError(f'Same-card workers failed: {statuses}')
        loaded_wall = monotonic() - start
        comparison = inspect(out, mixed, full)
        equal = all(row['same_first_input'] and row['same_policy_outputs'] and row['native_evaluator_rows_equal']
                    and not row['native_stream_differences'] for row in comparison.values())
        write(out / 'comparison.json', {'status': 'same_card_equivalent' if equal else 'same_card_changes_native_outputs',
                                       'measured_wall_s':loaded_wall, 'peak_polled_total_hbm_mib':peak,
                                       'mixed_scenes':mixed, 'full_steps':full, 'arms':comparison,
                                       'same_machine_measured_serial_end_to_end_s':sum(serial_wall.values()) if full else None,
                                       'serial_over_parallel_end_to_end':sum(serial_wall.values())/loaded_wall if full else None})
    except BaseException as exc:
        write(out / 'error.json', {'error': str(exc), 'peak_polled_total_hbm_mib': peak})
        raise
    finally:
        stop(children)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--mixed', action='store_true')
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--score-only', action='store_true')
    args = parser.parse_args()
    if not args.name.startswith('two-lane-dsw-') or Path(args.name).name != args.name:
        raise ValueError('Use a task-local two-lane probe identifier')
    if args.full and not args.mixed:
        parser.error('Use distinct reconstructions for the complete duration test')
    if args.score_only:
        score(ROOT / args.name, args.mixed, args.full)
    else:
        run(ROOT / args.name, args.mixed, args.full)
