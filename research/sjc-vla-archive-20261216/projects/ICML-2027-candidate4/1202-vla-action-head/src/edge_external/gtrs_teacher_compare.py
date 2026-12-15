"""Score locked TRAIN frames and compare behaviors on the existing source offset pairs."""

import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

import numpy as np

from gtrs_teacher_source import (CAMS, DRIVOR, DRIVOR_SHA, G2, OFFSETS, OUT, TASK, TRAIN,
                                 digest, frames, image_paths, read, utc, verify, write)

LABELS = ('GTRS-Dense-VoV-SimScale-expert', 'DrivoR-85k-NAVSIM-v1', 'G2-native', 'recorded')
PANEL = OUT / 'source-roster.json'


def load_drivor(device):
    import torch

    sys.path.insert(0, str(TASK / 'src'))
    from public_planner_teacher import TEAM_DRIVOR, UPSTREAM
    from public_planner_teacher_export import load_native

    cache = OUT / 'cache/drivor'
    for key in ('TMPDIR', 'TORCH_HOME', 'HF_HOME', 'XDG_CACHE_HOME', 'MPLCONFIGDIR', 'NUMBA_CACHE_DIR'):
        subdir = cache / key.lower()
        subdir.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(subdir)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1',
                      OPENSCENE_DATA_ROOT='/mnt/data/navsim', NUPLAN_MAPS_ROOT='/mnt/data/navsim/maps',
                      NUPLAN_MAP_VERSION='nuplan-maps-v1.0', NAVSIM_DEVKIT_ROOT=str(UPSTREAM), NAVSIM_EXP_ROOT=str(cache))
    sys.path[:0] = [str(UPSTREAM), str(TEAM_DRIVOR / 'nuplan-devkit'),
                   '/mnt/workspace/Alpamayo/1121-first-baselines/work/navsim/deps',
                   '/mnt/workspace/Alpamayo/1121-first-baselines/work/hugsim/runtime/deps']
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '8')))
    expert = load_native('v1', device, monotonic())
    if expert['identity']['checkpoint_sha256'] != DRIVOR_SHA:
        raise ValueError('Unexpected DrivoR weights')
    return expert


def infer_drivor(row, expert, device):
    import torch
    from public_planner_teacher import STATE

    k = row['frame_index']
    source = frames(row['raw_path'])
    past = source[k-3:k+1]
    if len(past) != 4 or past[-1]['token'] != row['token']:
        raise ValueError('Unexpected DrivoR anchor')
    reduced = []
    for j, frame in enumerate(past):
        sensors = set(expert['sensor'].get_sensors_at_iteration(j))
        if sensors != ({name.lower() for name in CAMS} if j == 3 else set()):
            raise ValueError('DrivoR four-anchor camera configuration changed')
        cams = {name: spec if name.lower() in sensors else {} for name, spec in frame['cams'].items()}
        reduced.append({**{key: frame[key] for key in STATE}, 'cams': cams, 'lidar_path': ''})
    for name, path in image_paths(row).items():
        if 'camera_sha256' in row:
            verify(path, row['camera_sha256'][name])
    anchor = expert['input'].from_scene_dict_list(reduced, Path(row['sensor_root']), 4, expert['sensor'])
    features = {}
    for builder in expert['agent'].get_feature_builders():
        features.update(builder.compute_features(anchor))
    if features['image'].shape != (4, 3, 672, 1148) or features['ego_status'].shape != (4, 11):
        raise ValueError('Unexpected native DrivoR feature shape')
    features = {key: value[None].to(device) for key, value in features.items()}
    with torch.inference_mode():
        data = expert['native_predictor'].predict_step((features, {}, [row['token']]), 0)
    poses = data[row['token']]['trajectory'].poses
    if poses.shape != (8, 3) or not np.isfinite(poses).all():
        raise ValueError('Invalid DrivoR plan')
    return poses.astype(np.float32, copy=False)


def drivor_offsets(device):
    """Use DrivoR's native feature builders and predictor on held source observations."""
    expert = load_drivor(device)
    rows = [pair[stream] for pair in read(PANEL)['simscale_offset_pairs'] for stream in ('clean', 'moved')]
    results = []
    for row in rows:
        results.append(infer_drivor(row, expert, device))
        print(len(results), row['token'], flush=True)
    path = OUT / 'drivor-offsets.npz'
    np.savez(path, tokens=[r['token'] for r in rows], poses=np.stack(results))
    write(OUT / 'drivor-offsets.json', {'source': digest(PANEL), 'sha256': digest(path), 'identity': expert['identity']})


def cached_drivor(rows):
    complete = read(DRIVOR / 'complete.json')
    verify(TRAIN / 'plan.json', complete['source_train_plan_sha256'])
    if complete['checkpoint_sha256'] != DRIVOR_SHA:
        raise ValueError('DrivoR-85k complete receipt changed')
    remaining = {row['token']: row['index'] for row in rows}
    found = {}
    for chunk in read(TRAIN / 'plan.json')['chunks']:
        subdir = DRIVOR / chunk['name']
        path = subdir / 'plans.npz'
        with np.load(path, allow_pickle=False) as db:
            matches = [(j, str(token)) for j, token in enumerate(db['token']) if token in remaining]
            if not matches:
                continue
            verify(subdir / 'complete.json', complete['shard_receipts_sha256'][chunk['name']])
            receipt = read(subdir / 'complete.json')
            if receipt['source_train_chunk_sha256'] != chunk['sha256']:
                raise ValueError('DrivoR signed source chunk alignment changed')
            verify(path, receipt['predictions_sha256'])
            ids, poses = db['index'], db['plan']
            for j, token in matches:
                if ids[j] != remaining.pop(token):
                    raise ValueError('DrivoR cached TRAIN index changed')
                found[token] = poses[j]
        if not remaining:
            break
    if remaining:
        raise ValueError(f'Incomplete DrivoR cached comparison {len(remaining)}')
    return np.stack([found[row['token']] for row in rows])


def prepare():
    panel = read(PANEL)
    real = panel['real']
    tokens = [row['token'] for row in real]
    top = OUT / 'top-one'
    receipt = read(top / 'complete.json')
    if receipt['source'] != digest(PANEL):
        raise ValueError('GTRS result used a changed source roster')
    verify(top / 'poses.npz', receipt['poses_sha256'])
    verify(G2 / 'capture/commands.npz', read(G2 / 'capture/complete.json')['commands'])
    verify(G2 / 'features/state.npz', read(G2 / 'features/complete.json')['state_sha'])
    with np.load(top / 'poses.npz', allow_pickle=False) as gtrs, np.load(G2 / 'capture/commands.npz', allow_pickle=False) as g2, np.load(G2 / 'features/state.npz', allow_pickle=False) as truth:
        if gtrs['tokens'][:len(real)].tolist() != tokens:
            raise ValueError('GTRS trajectory row order changed')
        ii = [int(np.flatnonzero(g2['tokens'] == token).item()) for token in tokens]
        jj = [int(np.flatnonzero(truth['tokens'] == token).item()) for token in tokens]
        if not np.array_equal(g2['a_indices'][ii], truth['a_indices'][jj]):
            raise ValueError('G2 and recorded TRAIN rows disagree')
        plan = np.stack([gtrs['poses'][:len(real)], cached_drivor(real), g2['poses'][ii, 0], truth['gt'][jj]], axis=1)
    file = OUT / 'commands.npz'
    np.savez(file, tokens=tokens, candidate_ids=np.tile(np.arange(len(LABELS)), (len(tokens), 1)), poses=plan)
    write(OUT / 'commands.json', {'source': digest(PANEL), 'sha256': digest(file), 'arms': LABELS, 'rows': len(tokens)})


def score(protocol):
    subprocess.run([sys.executable, '-Bu', str(TASK / 'src/score_candidates.py'), '--split', 'TRAIN',
                    '--protocol', protocol, '--input', str(OUT / 'commands.npz'), '--output', str(OUT / f'native-{protocol}'),
                    '--workers', '3', '--verify-per-scene', '4', '--batch-size', '2'], check=True,
                   env=dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1'))


def compare():
    source = read(PANEL)
    record = read(OUT / 'commands.json')
    verify(PANEL, record['source'])
    verify(OUT / 'commands.npz', record['sha256'])
    with np.load(OUT / 'commands.npz', allow_pickle=False) as commands:
        real, tokens = commands['poses'], commands['tokens']
    stats = {}
    fields = ('score', 'score_no_ec', 'ego_progress', 'no_at_fault_collisions', 'drivable_area_compliance',
              'driving_direction_compliance', 'traffic_light_compliance', 'time_to_collision_within_bound')
    tables = {}
    for protocol in ('v1', 'v2'):
        directory = OUT / f'native-{protocol}'
        proof = read(directory / 'complete.json')
        if proof['input_sha256'] != record['sha256'] or proof['scenes'] != len(tokens):
            raise ValueError('Wrong native scoring input')
        for name, sha in proof['files_sha256'].items():
            verify(directory / name, sha)
        scores = np.load(directory / 'metrics.npy', allow_pickle=False)
        stats[protocol] = {'metrics': {}, 'receipt': digest(directory / 'complete.json')}
        for metric in (item for item in fields if item in proof['metric_names']):
            values = scores[:, :, proof['metric_names'].index(metric)]
            stats[protocol]['metrics'][metric] = dict(zip(LABELS, values.mean(axis=0).tolist(), strict=True))
            tables[f'{protocol}:{metric}'] = values
    top = OUT / 'top-one'
    with np.load(top / 'poses.npz', allow_pickle=False) as gtrs, np.load(OUT / 'drivor-offsets.npz', allow_pickle=False) as drivor:
        verify(OUT / 'drivor-offsets.npz', read(OUT / 'drivor-offsets.json')['sha256'])
        if not np.array_equal(gtrs['tokens'][len(real):], drivor['tokens']):
            raise ValueError('Invalid offset panel pairing')
        moved_teacher = gtrs['poses'][len(real):].reshape(-1, 2, 8, 3)
        moved_drivor = drivor['poses'].reshape(-1, 2, 8, 3)
    capture = OFFSETS / 'captures/fit'
    capture_proof = read(capture / 'complete.json')
    if capture_proof['roster'] != source['offset_roster_sha256']:
        raise ValueError('Original offset G2 capture used different observations')
    order = [x['capture_index'] for x in source['simscale_offset_pairs']]
    captured = []
    for name in ('expert', 'gt'):
        path = capture / (name + '.npy')
        verify(path, capture_proof['files'][name])
        captured.append(np.load(path, allow_pickle=False, mmap_mode='r')[order])
    offsets = np.stack([moved_teacher, moved_drivor, *captured], axis=2)
    np.savez(OUT / 'offset-comparison.npz', poses=offsets, tokens=[r['child'] for r in source['simscale_offset_pairs']])
    diagnostics = []
    for i, poses in enumerate(real):
        for arm, label in enumerate(LABELS):
            diagnostics.append({'scope': 'real_train', 'token': str(tokens[i]), 'arm': label,
                                **geometry(poses[arm], poses[-1]), **{k: float(v[i, arm]) for k, v in tables.items()}})
    for i, poses in enumerate(offsets):
        token = source['simscale_offset_pairs'][i]['child']
        for stream, name in enumerate(('clean', 'moved')):
            for arm, label in enumerate(LABELS):
                diagnostics.append({'scope': name, 'token': token, 'arm': label,
                                    **geometry(poses[stream, arm], poses[stream, -1])})
    csv_path = OUT / 'paired-source-scenes.csv'
    with csv_path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(diagnostics[0]))
        writer.writeheader()
        writer.writerows(diagnostics)
    changes = np.linalg.norm(offsets[:, 1, :, :, :2] - offsets[:, 0, :, :, :2], axis=-1).mean(axis=-1)
    means = {}
    for scope in ('real_train', 'clean', 'moved'):
        means[scope] = {label: {key: float(np.mean([r[key] for r in diagnostics if r['scope'] == scope and r['arm'] == label]))
                         for key in geometry(real[0, 0], real[0, -1])} for label in LABELS}
    write(OUT / 'comparison.json', {'completed_utc': utc(), 'source': digest(PANEL), 'rows': len(real),
          'offset_pairs': len(offsets), 'native': stats, 'geometry': means, 'pairs_sha256': digest(csv_path),
          'source_clean_moved_ade_m': dict(zip(LABELS, changes.mean(axis=0).tolist(), strict=True)),
          'real_gtrs_vs_drivor': compare_plans(real[:, 0], real[:, 1]), 'real_gtrs_vs_g2': compare_plans(real[:, 0], real[:, 2]),
          'moved_gtrs_vs_drivor': compare_plans(offsets[:, 1, 0], offsets[:, 1, 1]),
          'moved_gtrs_vs_g2': compare_plans(offsets[:, 1, 0], offsets[:, 1, 2]),
          'offset_native_metrics': 'unavailable for the perturbed state; geometry only',
          'native_v2_scope': 'Within-scene score without extended comfort; no complete NAVSIM v2 score.'})


def geometry(poses, recorded):
    diff = np.linalg.norm(poses[:, :2] - recorded[:, :2], axis=-1)
    yaw = (poses[:, 2] - recorded[:, 2] + np.pi) % (2 * np.pi) - np.pi
    return {'ade_vs_recorded_m': float(diff.mean()), 'fde_vs_recorded_m': float(diff[-1]),
            'mean_abs_yaw_vs_recorded_deg': float(np.rad2deg(np.abs(yaw).mean())), 'first_half_second_travel_m': float(np.linalg.norm(poses[0, :2])),
            'first_half_second_turn_deg': float(np.rad2deg(poses[0, 2])), 'final_forward_x_m': float(poses[-1, 0])}


def compare_plans(first, other):
    dxy = np.linalg.norm(first[..., :2] - other[..., :2], axis=-1)
    yaw = (first[..., 2] - other[..., 2] + np.pi) % (2 * np.pi) - np.pi
    return {'mean_displacement_m': float(dxy.mean()), 'mean_first_half_second_difference_m': float(dxy[:, 0].mean()),
            'mean_abs_first_half_second_yaw_difference_deg': float(np.rad2deg(np.abs(yaw[:, 0]).mean())),
            'cases_mean_displacement_ge_1m': int((dxy.mean(axis=1) >= 1.).sum())}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('drivor-offsets', 'prepare', 'v1', 'v2', 'compare'))
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    if args.action == 'drivor-offsets':
        drivor_offsets(args.device)
    elif args.action == 'prepare':
        prepare()
    elif args.action == 'compare':
        compare()
    else:
        score(args.action)
