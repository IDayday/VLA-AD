"""Build the private, anonymous numerical HUGSIM portion of the replication bundle."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

TASK = Path(__file__).resolve().parents[1]
PACK = TASK / 'reproduction'
INPUT = TASK / 'inputs' / 'hug'
RECEIPTS = TASK / 'results' / 'hug'
CORE_POLICIES = {'exhaustive', 'given_front', 'local_fixed', 'local_optimal', 'fixed', 'gbs', 'ec2', 'lookahead'}
WORLDS = ('brake2', 'brake08', 'cruise', 'accelerate12', 'accelerate_then_brake', 'brake_then_accelerate')
DATASETS = {'nuscenes', 'waymo', 'kitti360', 'kitti-360', 'pandaset'}
INPUT_KINDS = ('native', 'arrays', 'array_receipt', 'physical', 'candidates')


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, value):
    with path.open('x', encoding='utf-8') as out:
        json.dump(value, out, allow_nan=False, separators=(',', ':'), sort_keys=True)
        out.write('\n')


def files_for(row):
    identifier = row['id']
    arrays = INPUT / 'controls' / f'{identifier}.npz'
    return dict(native=RECEIPTS / row['split'] / f'{identifier}.json', arrays=arrays,
                array_receipt=arrays.with_suffix('.json'), physical=INPUT / 'physical' / f'{identifier}.json',
                candidates=INPUT / 'candidates' / f'{identifier}.json')


def readiness(mode):
    roster_path = INPUT / 'roster.json'
    roster = load(roster_path)
    selected = roster['rows'] if mode == 'formal' else [r for r in roster['rows'] if r['split'] == 'development'][:2]
    expected = {'development': 16, 'confirmation': 57} if mode == 'formal' else {'development': 2}
    if dict(Counter(r['split'] for r in selected)) != expected:
        raise ValueError('Source roster differs from the expected preregistered population')
    if tuple(roster['worlds']) != WORLDS or not all(r['dataset'] in DATASETS for r in selected):
        raise ValueError('Unrecognized corpus or intervention scheme')
    # This scan checks presence only and leaves all formal labels unopened.
    availability = {name: Counter(dict.fromkeys(INPUT_KINDS, 0)) for name in expected}
    complete = Counter()
    for row in selected:
        present = {k: path.is_file() for k, path in files_for(row).items()}
        availability[row['split']].update(k for k, found in present.items() if found)
        complete[row['split']] += int(all(present.values()))
    locked = (INPUT / 'confirmation-lock.json').is_file() if mode == 'formal' else True
    status = dict(mode=mode, expected=expected, available={k: dict(v) for k, v in availability.items()},
                  complete=dict(complete), confirmation_lock_required=mode == 'formal',
                  confirmation_lock_present=locked if mode == 'formal' else None, ready=dict(complete) == expected and locked)
    return selected, roster_path, status


def check_record(row, paths, roster_sha):
    rec, controls = load(paths['native']), load(paths['array_receipt'])
    if rec['id'] != row['id'] or rec['split'] != row['split'] or rec['roster_sha256'] != roster_sha:
        raise ValueError('Mismatched event receipt')
    if not rec['all_tables_agree'] or any(rec['disagreements'].values()):
        raise ValueError('Native receipt failed the recorded agreement criterion')
    for which, field in (('arrays', 'controls_sha256'), ('physical', 'physical_sha256'), ('candidates', 'candidates_sha256')):
        if digest(paths[which]) != controls[field]:
            raise ValueError(f'Input drift for {which}')
    if rec['candidates'] != controls:
        raise ValueError('Native run uses a different control binding')
    for name in ('acquisition.py', 'acquisition_api.py', 'hug_geometry.py'):
        if rec['code'][name] != digest(PACK / 'core' / name):
            raise ValueError(f'Shipped scientific code differs from native run for {name}')
    return rec


def relative_foreground(physical, poses, displacement):
    origin = np.asarray(poses[0, 0, :3], float)
    raw = np.asarray(physical['actor_boxes_prefix']['slow'][-1], float)
    assert np.array_equal(raw, physical['actor_boxes_prefix']['fast'][-1]), 'Actor anchors differ'
    c, s = np.cos(origin[2]), np.sin(origin[2])
    anchor = raw.copy()
    anchor[:2] = np.asarray([[c, s], [-s, c]]) @ (raw[:2] - origin[:2])
    anchor[2] = 0.0
    anchor[6] = np.arctan2(np.sin(raw[6] - origin[2]), np.cos(raw[6] - origin[2]))
    tracks = np.broadcast_to(anchor, (*displacement.shape, 7)).copy()
    tracks[..., :2] += displacement[..., None] * np.asarray([np.cos(anchor[6]), np.sin(anchor[6])])
    return tracks.tolist()


def clean_event(record):
    return {k: record[k] for k in ('w', 'a', 'bit', 'steps', 'terminal', 'step_flags', 'elapsed_s')}


def clean_method(record):
    return {**{k: record[k] for k in ('values', 'n_queries', 'all_query_s', 'operating_s')},
            'events': [clean_event(r) for r in record['events']]}


def export_case(row, roster_sha, alias, group, recording, dev_prior, audit_prior):
    paths = files_for(row)
    rec = check_record(row, paths, roster_sha)
    with np.load(paths['arrays'], allow_pickle=False) as data:
        unique = np.unique(data['representative'])
        alias_map = [int(np.flatnonzero(unique == c)[0]) for c in data['representative']]
        if rec['alias'] != alias_map or rec['canonical'] != unique.tolist() or tuple(rec['worlds']) != WORLDS:
            raise ValueError('Alias or intervention drift')
        controls = data['controls'][unique]
        pose = data['local_xy_yaw'][unique]
        shifts = data['displacement']
        actor = relative_foreground(load(paths['physical']), data['world_poses'][unique], shifts)
    methods = rec['methods']
    if not {'exhaustive', 'given_front'} <= methods.keys() or not methods.keys() <= CORE_POLICIES:
        raise ValueError('Unexpected method roster')
    geom_fields = ('labels', 'foreground', 'background_collision', 'closest_absolute_sat_margin_m', 'foreground_seconds',
                   'cold_checkpoint_index_seconds', 'all_cells_after_index_seconds')
    return {'case': alias, 'road': group, 'recording': recording, 'corpus': row['dataset'], 'split': row['split'],
            'controls': controls.tolist(), 'candidate_paths': pose.tolist(), 'displacement': shifts.tolist(),
            'foreground_boxes': actor, 'aliases': alias_map, 'canonical_raw_indices': unique.tolist(),
            'worlds': list(WORLDS), 'step_seconds': .25, 'evaluation_steps': 16,
            'route_safe_for_factorization': rec['eligible'], 'route_minimum_margin': rec['route_min_margin_m'],
            'online_prior_cases': dev_prior, 'analysis_prior_cases': audit_prior,
            'native_methods': {k: clean_method(v) for k, v in methods.items()},
            'full_geometry_receipt': {k: rec['whitebox'][k] for k in geom_fields},
            'recorded_seconds': {'setup': rec['setup_seconds'], 'route_guard': rec['route_guard_seconds'],
                                 'teacher': {k: rec['teacher_preparation'][k] for k in ('geometry_s', 'model_build_s')},
                                 'mode': 'original-native'}}


def export(mode, output, rows, roster_path, status):
    output = output.resolve()
    if output.exists():
        raise FileExistsError('Select a new output dataset directory')
    output.parent.mkdir(parents=True, exist_ok=True)
    aliases = {r['id']: f'case-{i:03d}' for i, r in enumerate(rows, 1)}
    groups = {key: f'road-{j:03d}' for j, key in enumerate(sorted({r['group'] for r in rows}), 1)}
    classes = load(INPUT / 'recording-classes.json')['rows']
    raw_recordings = {classes[r['id']]['recording'] for r in rows}
    recordings = {key: f'recording-{j:03d}' for j, key in enumerate(sorted(raw_recordings), 1)}
    roster_sha = digest(roster_path)
    if mode == 'formal':
        lock = load(INPUT / 'confirmation-lock.json')
        if lock['roster_sha256'] != roster_sha:
            raise ValueError('Selected strategy lock and roster differ')
        dev = [r['id'] for r in lock['dev']]
        if set(dev) != {r['id'] for r in rows if r['split'] == 'development'} or len(dev) != 16:
            raise ValueError('The locked empirical prior must use exactly 16 development cases')
        for ref in lock['dev']:
            path = RECEIPTS / 'development' / f'{ref["id"]}.json'
            if digest(path) != ref['sha256']:
                raise ValueError('Historical native receipt changed after freeze')
        comparison = {k: lock[k] for k in ('local', 'joint', 'generic')}
    else:
        dev = [r['id'] for r in rows]
        comparison = dict(local='local_optimal', joint='gbs', generic='gbs')
    with TemporaryDirectory(dir=output.parent, prefix='.replication-') as tmp:
        root = Path(tmp) / 'dataset'
        root.mkdir()
        cases = root / 'cases'
        cases.mkdir()
        files = []
        for row in rows:
            identifier = row['id']
            name = aliases[identifier]
            replay_prior = [aliases[c] for c in dev if c != identifier]
            online_prior = replay_prior if row['split'] == 'confirmation' else []
            doc = export_case(row, roster_sha, name, groups[row['group']], recordings[classes[identifier]['recording']],
                              online_prior, replay_prior)
            path = cases / f'{name}.json'
            write(path, doc)
            files.append(dict(case=name, path=path.relative_to(root).as_posix(), sha256=digest(path), split=row['split'],
                              worlds=len(doc['worlds']), actions=len(doc['candidate_paths'])))
        write(root / 'manifest.json', dict(format='driving-hug-numeric-v1', mode=mode, expected=status['expected'],
             cases=files, primary_methods=comparison, observations='anonymous measured native feedback and study-generated trajectories'))
        shutil.move(root, output)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('development', 'formal'), required=True)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    rows, roster, status = readiness(args.mode)
    print(json.dumps(status, indent=2))
    if not status['ready']:
        raise SystemExit(2)
    if args.check:
        return
    output = args.output or PACK / 'data' / args.mode
    if not output.resolve().is_relative_to(PACK.resolve()):
        parser.error('Export must stay inside the private reproduction directory')
    export(args.mode, output, rows, roster, status)


if __name__ == '__main__':
    main()
