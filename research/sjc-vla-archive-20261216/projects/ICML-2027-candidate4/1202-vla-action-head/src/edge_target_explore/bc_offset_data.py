"""Bind both sides of the already captured, time-matched source replacement."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import pickle
import sys

import numpy as np

from bc_expand import BATCH, ROOT as EXPANSION, TASK, array, atomic_file, bind, digest, read, unchanged

sys.path[:0] = [str(TASK / 'src'), str(TASK / 'src/edge_backbone')]
from features_online import prompt_and_aux, relative_poses
from sft_contract import WEIGHTS_SHA256


ROOT = TASK / 'runtime/edge-target-explore/bc-paired-offset'
RECOVERY = TASK / 'runtime/edge-source-recovery'
CAPTURE = RECOVERY / 'captures/fit'
PLAN = TASK / 'research/edge-bc-paired-offset.md'
CAMERAS = ('CAM_F0', 'CAM_L0', 'CAM_R0', 'CAM_L2', 'CAM_R2')
PAIR_COUNT = 2048
ORDINARY_COUNT = PAIR_COUNT * 7
PAIR_BATCH = BATCH // 8
UPDATES = PAIR_COUNT // PAIR_BATCH
ORDINARY_BATCH = BATCH - PAIR_BATCH
GROUPS = ('clean', 'moved')
LR = .000016


def inspect_frames(row, scene, expected_at, expected_front, expected_aux, expected_future):
    i = row['frame_index']
    frame = scene[i]
    current = frame['timestamp']
    if frame['token'] != row['token'] or current != expected_at or i < 3 or i + 9 > len(scene):
        raise ValueError(f'Changed source frame identity for {row["token"]}')
    window = scene[i - 3:i + 9]
    cadence = np.diff([one['timestamp'] for one in window])
    if np.any(abs(cadence - 500000) > 50000):
        raise ValueError(f'Invalid past or future clock for {row["token"]}')
    root = Path(row['sensor_root'])
    for observation in window[:4]:
        for camera in CAMERAS:
            image = root / observation['cams'][camera]['data_path']
            if not image.is_file():
                raise FileNotFoundError(image)
    front = root / frame['cams']['CAM_F0']['data_path']
    aux = prompt_and_aux({'raw_states': window[:4], 'token': row['token']})[1]
    future = relative_poses(window[3:], 0)[1:]
    if digest(front) != expected_front or not np.array_equal(aux, expected_aux) or not np.array_equal(future, expected_future):
        raise ValueError(f'Camera, causal state or local future changed for {row["token"]}')
    quaternion = np.asarray(frame['ego2global_rotation'], dtype=np.float64)
    return np.asarray(frame['ego2global_translation'][:2], dtype=np.float64), quaternion / np.linalg.norm(quaternion)


def audit_pairs(pairs, captured):
    roster = RECOVERY / 'rosters/fit.json'
    proof = read(roster.with_name('fit-accepted.json'))
    if (captured['rows'], proof['rows'], len(pairs), len(captured['devices']), len(set(captured['devices']))) != (
            PAIR_COUNT, PAIR_COUNT, PAIR_COUNT, 16, 16):
        raise ValueError('The original 16-device paired source capture is incomplete')
    if captured['roster'] != digest(roster) or proof['roster'] != captured['roster'] or proof['registered'] != captured['registered']:
        raise ValueError('Changed paired source roster or original study signatures')
    source_files = {k: bind(CAPTURE / (k + '.npy')) for k in ('gt', 'aux', 'z', 'q', 'offset')}
    if any(info['sha256'] != captured['files'][key] for key, info in source_files.items()):
        raise ValueError('A frozen G2 source tensor or demonstration file changed')
    for i, uuid in enumerate(captured['devices']):
        lane = f'rank-{i:02}'
        receipt = read(CAPTURE / (lane + '.json'))
        if (receipt['uuid'] != uuid or receipt['source'] != WEIGHTS_SHA256 or receipt['registered'] != captured['registered']
                or receipt['payload'] != captured['parts'][lane + '.npz'] or receipt['rows'] != PAIR_COUNT // 16):
            raise ValueError(f'G2 provenance changed for source capture {lane}')
    buffers = {k: np.load(TASK / v['path'], mmap_mode='r', allow_pickle=False) for k, v in source_files.items()}
    z, query, aux, gt, offset = [buffers[k] for k in ('z', 'q', 'aux', 'gt', 'offset')]
    if (z.shape != (PAIR_COUNT, 2, 132, 2048) or query.shape != (PAIR_COUNT, 2, 2048)
            or z.dtype != np.uint16 or query.dtype != np.uint16 or aux.shape != (PAIR_COUNT, 2, 24)
            or gt.shape != (PAIR_COUNT, 2, 8, 3) or not np.isfinite(aux).all() or not np.isfinite(gt).all()
            or np.any(np.all(query[:, 0] == query[:, 1], axis=1))):
        raise ValueError('Invalid or duplicated frozen paired features and local futures')

    work = defaultdict(list)
    for j, pair in enumerate(pairs):
        work[pair['clean']['raw_path']].append(j)
    def inspect_recording(work_item):
        name, indices = work_item
        with Path(name).open('rb') as f:
            clean = pickle.load(f)
        outcome = []
        for j in indices:
            pair = pairs[j]
            moved = pair['moved']
            with Path(moved['raw_path']).open('rb') as f:
                offset_scene = pickle.load(f)
            delta = pair['clock_delta_us']
            one, q1 = inspect_frames(pair['clean'], clean, pair['at_us'] + delta, pair['front_sha'][0], aux[j, 0], gt[j, 0])
            two, q2 = inspect_frames(moved, offset_scene, pair['at_us'], pair['front_sha'][1], aux[j, 1], gt[j, 1])
            distance = np.linalg.norm(two - one)
            rotation = 2 * np.arccos(np.clip(abs(q1 @ q2), 0, 1))
            if not np.isclose(distance, offset[j], atol=1e-6) or abs(delta) > 40000 or pair['front_sha'][0] == pair['front_sha'][1]:
                raise ValueError(f'Pair is unaligned or physically inconsistent: {pair["parent"]}')
            if distance <= .05 and rotation <= .01:
                raise ValueError(f'No effective change of ego pose for {pair["parent"]}')
            outcome.append((distance, rotation, abs(delta)))
        return outcome
    with ThreadPoolExecutor(6) as workers:
        values = np.asarray([row for recording in workers.map(inspect_recording, sorted(work.items())) for row in recording])
    if len(values) != PAIR_COUNT or np.any(np.all(gt[:, 0] == gt[:, 1], axis=(1, 2))):
        raise ValueError('A paired source future was duplicated or omitted')
    return source_files, {'pairs': len(values), 'unique_raw_recordings': len(work), 'devices': len(captured['devices']),
                          'gt_parity_each_state': 2 * len(values), 'aux_parity_each_state': 2 * len(values),
                          'camera_slots_verified': 2 * len(values) * 4 * len(CAMERAS),
                          'absolute_clock_difference_max_us': int(values[:, 2].max()),
                          'translation_m_q0_5_50_95_100': np.quantile(values[:, 0], [0, .05, .5, .95, 1]).tolist(),
                          'quaternion_rotation_rad_q0_5_50_95_100': np.quantile(values[:, 1], [0, .05, .5, .95, 1]).tolist(),
                          'distinct_local_futures': int(np.sum(np.any(gt[:, 0] != gt[:, 1], axis=(1, 2))))}


def allocate_ordinary(pairs):
    clean_tokens = {p['clean']['token'] for p in pairs}
    coordinates = [(array(split, 'session').astype(str), array(split, 'token').astype(str)) for split in ('TRAIN', 'TUNE')]
    all_records = np.concatenate([item[0] for item in coordinates])
    all_tokens = np.concatenate([item[1] for item in coordinates])
    allowed = np.flatnonzero(~np.isin(all_tokens, list(clean_tokens)))
    if len(clean_tokens) != PAIR_COUNT or len({p['moved']['token'] for p in pairs}) != PAIR_COUNT or len(set(all_tokens)) != 103288:
        raise ValueError('The pooled source or exact paired observation identity changed')
    records, counts = np.unique(all_records[allowed], return_counts=True)
    exact = ORDINARY_COUNT * counts / len(allowed)
    quota = np.floor(exact).astype(int)
    priority = sorted(range(len(records)), key=lambda j: (quota[j] - exact[j], records[j]))
    for j in priority[:ORDINARY_COUNT - int(quota.sum())]:
        quota[j] += 1
    rng = np.random.default_rng(271565)
    chosen = np.sort(np.concatenate([rng.choice(allowed[all_records[allowed] == log], size=n, replace=False)
                                     for log, n in zip(records, quota, strict=True) if n]))
    if len(np.unique(chosen)) != ORDINARY_COUNT or set(all_tokens[chosen]) & clean_tokens:
        raise ValueError('Invalid matched ordinary-source cohort')
    training_n = len(coordinates[0][0])
    return chosen, {'recordings': len(np.unique(all_records[chosen])), 'train': int(np.sum(chosen < training_n)),
                    'tune': int(np.sum(chosen >= training_n)), 'paired_clean_observations_already_in_union': len(clean_tokens & set(all_tokens)),
                    'ordinary_token_order_sha256': hashlib.sha256('\n'.join(all_tokens[chosen]).encode()).hexdigest()}


def register():
    roster = RECOVERY / 'rosters/fit.json'
    pairs = read(roster)
    frozen = EXPANSION / 'source-frozen.json'
    source = read(frozen)
    train_tokens = dict(zip(array('TRAIN', 'token').astype(str), array('TRAIN', 'session').astype(str), strict=True))
    allowed = all(p['role'] == 'fit' and train_tokens[p['parent']] == p['recording'] for p in pairs)
    if not allowed or len({p['parent'] for p in pairs}) != PAIR_COUNT or source['distinct_expanded'] != 103288:
        raise ValueError('Unexpected source or paired parent membership')
    if any(v['token_overlap'] or v['recording_overlap'] for v in source['no_target_overlap'].values()):
        raise ValueError('Ordinary or paired source recordings touch a held evaluation set')
    chosen, ordinary = allocate_ordinary(pairs)
    source_files, audit = audit_pairs(pairs, read(CAPTURE / 'complete.json'))
    ROOT.mkdir(exist_ok=True, parents=True)
    path = ROOT / 'ordinary-rows.npy'
    if path.is_file():
        if not np.array_equal(np.load(path, allow_pickle=False), chosen):
            raise ValueError('Changed ordinary continuation positions')
    else:
        atomic_file(path, lambda f: np.save(f, chosen, allow_pickle=False))
    doc = {'contract': bind(PLAN), 'original_pooled_source': bind(frozen), 'ordinary_indices': bind(path),
           'pair_roster': bind(roster), 'capture': bind(CAPTURE / 'complete.json'), 'capture_weights': WEIGHTS_SHA256,
           'pair_capture_data': source_files, 'ordinary': ordinary, 'pair_audit': audit,
           'pair_rows': PAIR_COUNT, 'ordinary_rows': ORDINARY_COUNT, 'pair_per_batch': PAIR_BATCH,
           'ordinary_per_batch': ORDINARY_BATCH, 'total_updates': UPDATES, 'lr': LR}
    unchanged(ROOT / 'source-accepted.json', doc)
    print(audit, ordinary, flush=True)


if __name__ == '__main__':
    register()
