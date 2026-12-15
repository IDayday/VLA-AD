"""Generate time-bounded Super auto-labels on scored NAVTEST examples."""
import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import csv
import hashlib
from itertools import product
from pathlib import Path
import pickle
import sqlite3
import time

import numpy as np

from full_navtest import MANIFEST, RUN, SEED, TOTAL, read, utc
from prepare import CAMERAS, DB_ROOT, OFFSETS, TASK, local_trajectory, pose_from_nuplan, write_json

ROOT = TASK / 'work/navtest-official-autolabel'
INPUT = ROOT / 'input'
FAILURE_COLUMNS = ('no_at_fault_collisions', 'drivable_area_compliance', 'driving_direction_compliance',
                   'traffic_light_compliance', 'time_to_collision_within_bound')
PERFORMANCE = ('failed', 'successful', 'intermediate')
MOTION = ('left', 'right', 'stop_or_slow', 'through_or_speed_up')


def stable_order(row):
    return hashlib.sha256(f"navtest-autolabel:{SEED}:{row['token']}".encode()).digest()


def choose():
    with (RUN / 'v2-per-scene.csv').open() as stream:
        epdms = {r['token']: r for r in csv.DictReader(stream) if int(r['seed']) == SEED}
    with (RUN / 'v1-per-scene.csv').open() as stream:
        pdms = {r['token']: float(r['score']) for r in csv.DictReader(stream) if int(r['seed']) == SEED}
    with (RUN / 'annotation-quality/motion-audit.csv').open() as stream:
        motion = {r['token']: r for r in csv.DictReader(stream)}
    cases = read(MANIFEST)
    if len(cases) != TOTAL or any(set(c) != {r['token'] for r in cases} for c in (epdms, pdms, motion)):
        raise ValueError('Scores and scene evidence must match the accepted NAVTEST split')
    strata = defaultdict(list)
    for case in cases:
        key = case['token']
        score = float(epdms[key]['score'])
        issues = [k for k in FAILURE_COLUMNS if float(epdms[key][k]) < 1]
        performance = 'failed' if score < .55 or issues else 'successful' if score >= .90 else 'intermediate'
        row = motion[key]
        direction = row['logged_direction']
        initial = float(row['observed_speed_m_s'])
        terminal = float(row['logged_end_speed_m_s']) if row['logged_end_speed_m_s'] else None
        maneuver = direction if direction in ('left', 'right') else (
            'stop_or_slow' if terminal is not None and (terminal < 1 or initial - terminal > 1.5)
            else 'through_or_speed_up')
        strata[performance, maneuver].append(case | {'performance': performance, 'motion': maneuver,
          'PDMS': pdms[key], 'ePDMS': score, 'metric_flags': issues, 'navigation': row['nav'], 'split': 'TEST'})
    selected = {}
    used = defaultdict(list)
    for cell in product(PERFORMANCE, MOTION):
        ordered = sorted(strata[cell], key=stable_order)
        # Put distinct error types early so a time limit still gives safety-failure coverage.
        heads = {}
        for row in ordered:
            key = row['metric_flags'][0] if row['metric_flags'] else 'none'
            heads.setdefault(key, row)
        priority = {row['token'] for row in heads.values()}
        preferred = [*heads.values(), *(row for row in ordered if row['token'] not in priority)]
        selected[cell] = deque()
        for row in preferred:
            frames = used[row['log_name']]
            if any(abs(row['frame_index'] - index) < 6 for index in frames):
                continue
            frames.append(row['frame_index'])
            selected[cell].append(row)
            if len(selected[cell]) >= 70:
                break
    rows = []
    for _ in range(70):
        for items in selected.values():
            if items:
                rows.append(items.popleft())
    return rows, Counter(f'{p}/{m}' for p, m in strata for _ in strata[p, m])


def prepare_log(rows):
    case = rows[0]
    log = case['log_name']
    with open(case['raw_path'], 'rb') as stream:
        frames = pickle.load(stream)
    stamps = np.asarray([f['timestamp'] for f in frames], dtype=np.int64)
    xyz = np.asarray([f['ego2global_translation'] for f in frames])
    quat = np.asarray([f['ego2global_rotation'] for f in frames])
    continuous = np.array([a['sample_next'] == b['token'] and b['sample_prev'] == a['token']
                           for a, b in zip(frames, frames[1:])]) & (np.diff(stamps) > 400_000) & (np.diff(stamps) < 600_000)
    observations, prepared, result = {}, {}, []
    databases = [root / f'{log}.db' for root in (DB_ROOT.with_name('test'), DB_ROOT,
                 Path('/mnt/data/nuplan-full/mini_extra/unzip/data/cache/mini'))]
    with ExitStack() as stack:
        for row in rows:
            i = row['frame_index']
            if i < 3 or frames[i]['token'] != row['token']:
                raise ValueError(f"Unaligned NAVTEST anchor {row['token']}")
            for k in range(i - 3, i + 1):
                if k not in observations:
                    cams = frames[k]['cams']
                    paths = [str(Path(row['sensor_root']) / cams[c]['data_path']) for c in CAMERAS.values()]
                    camera = np.asarray(cams['CAM_F0']['cam_intrinsic'])
                    observations[k] = (paths, camera[0, 0], camera[0, 2], camera[1, 2], int(stamps[k]))
            source = 'navsim_pose'
            end = np.searchsorted(stamps, stamps[i] + OFFSETS[-1])
            pose = None
            if end < len(stamps) and continuous[i - 3:end].all():
                start = i - 3
                if stamps[start] - stamps[i] > OFFSETS[0] and start and continuous[start - 1]:
                    start -= 1
                window = slice(start, end + 1)
                pose = local_trajectory(stamps[window], xyz[window], quat[window], stamps[i])
            if pose is None:
                for db in databases:
                    if db.is_file():
                        conn = stack.enter_context(_open_database(db))
                        pose = pose_from_nuplan(conn, row['token'], int(stamps[i]), xyz[i])
                        if pose is not None:
                            source = 'nuplan_pose'
                            break
            images = all(Path(path).is_file() for k in range(i - 3, i + 1) for path in observations[k][0])
            state = 'ready' if images and pose is not None else 'missing_images' if not images else 'missing_future_pose'
            result.append(row | {'status': state, 'trajectory_source': source if pose is not None else None})
            if state == 'ready':
                prepared[i] = pose
    if prepared:
        with (INPUT / f'{log}.pkl').open('wb') as stream:
            pickle.dump((observations, prepared), stream, protocol=5)
    return result


def _open_database(path):
    from contextlib import closing
    return closing(sqlite3.connect(path.as_uri() + '?mode=ro&immutable=1', uri=True))


def prepare():
    INPUT.mkdir(parents=True, exist_ok=True)
    rows, strata = choose()
    groups = defaultdict(list)
    for row in rows:
        groups[row['log_name']].append(row)
    with ProcessPoolExecutor(max_workers=8) as workers:
        actual = {row['token']: row for group in workers.map(prepare_log, groups.values()) for row in group}
    manifest = [actual[r['token']] for r in rows]
    write_json(ROOT / 'sampling.json', {'seed': SEED, 'population': TOTAL, 'population_strata': dict(strata),
               'candidate_count': len(manifest), 'input_status': dict(Counter(r['status'] for r in manifest))})
    write_json(ROOT / 'input-gaps.json', [row for row in manifest if row['status'] != 'ready'])
    write_json(ROOT / 'manifest.json', manifest)
    print('Prepared candidate rows:', len(manifest), Counter(r['status'] for r in manifest), flush=True)


def generate(deadline):
    import torch
    from annotate import label, load_model

    torch.set_num_threads(1)
    outputs = ROOT / 'labels'
    outputs.mkdir(parents=True, exist_ok=True)
    model = load_model()
    print('Model loaded', utc(), flush=True)
    manifest = ROOT / 'manifest.json'
    while not manifest.is_file() and time.time() + 25 < deadline:
        time.sleep(1)
    rows = [r for r in read(manifest) if r['status'] == 'ready']
    prior = read(ROOT / 'interruption.json') if (ROOT / 'interruption.json').is_file() else None
    successes = len(list(outputs.glob('*.json'))) - len(list(outputs.glob('*-error.json')))
    errors = len(list(outputs.glob('*-error.json')))
    inspected = successes + errors
    if inspected:
        prefix = {r['token'] for r in rows[:inspected]}
        prior_tokens = {p.stem.removesuffix('-error') for p in outputs.glob('*.json')}
        if not prior or prior_tokens != prefix or len(prefix) != inspected:
            raise ValueError('Resumption requires an interruption receipt and a committed input prefix')
    session_start, started = time.monotonic(), utc()
    for row in rows[inspected:]:
        if time.time() + 22 >= deadline:
            break
        token = row['token']
        tick = time.monotonic()
        try:
            record = label(model, row, INPUT)
        except (ValueError, OSError) as error:
            write_json(outputs / f'{token}-error.json', {'token': token, 'type': type(error).__name__, 'error': str(error)})
            errors += 1
        else:
            write_json(outputs / f'{token}.json', record | {'seconds': time.monotonic() - tick,
                       'future_conditioning': 'recorded'})
            successes += 1
        inspected += 1
        if inspected == 1 or inspected % 12 == 0:
            print(f'labelled {successes}, errors {errors}, attempted {inspected}: {utc()}', flush=True)
    active_seconds = time.monotonic() - session_start
    receipt = {'status': 'COMPLETE_TIMEBOX', 'started': prior['started'] if prior else started, 'ended': utc(),
               'deadline_epoch': deadline, 'seconds': active_seconds + (prior['committed_seconds'] if prior else 0),
               'available': len(rows), 'attempted': inspected, 'labeled': successes, 'errors': errors,
               'peak_gib': torch.cuda.max_memory_allocated() / 2**30}
    if prior:
        receipt['interruption'] = prior
        receipt['resumed_at'] = started
    write_json(ROOT / 'generation.json', receipt)
    print(receipt, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'generate'))
    parser.add_argument('--deadline', type=float)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare()
    else:
        if not args.deadline or args.deadline <= time.time():
            parser.error('--deadline must be a future Unix timestamp')
        generate(args.deadline)
