"""Build all NAVTRAIN inputs with stable tokens, preserving any input gaps."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
from pathlib import Path
import pickle
import re
import sqlite3

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

TASK = Path(__file__).resolve().parents[1]
DATA = TASK.parents[1] / 'ReCogDrive/1102-navsim_v2_epdms_evaluation/resources/DATA.json'
DB_ROOT = Path('/mnt/data/nuplan-full/full_root/splits/trainval')
CAMERAS = {0: 'CAM_L0', 1: 'CAM_F0', 2: 'CAM_R0', 3: 'CAM_L2', 5: 'CAM_R2', 6: 'CAM_F0'}
OFFSETS = np.r_[np.arange(-15, 1), np.arange(1, 65)] * 100_000


def write_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)


def local_trajectory(times, xyz, quats, t0, offsets=OFFSETS):
    times = times - t0
    # NAVSIM's synchronized sensor clock can put the first 2 Hz frame a few
    # hundred microseconds inside the nominal 1.5 s history boundary.
    if times[0] > offsets[0] + 2_000 or times[-1] < offsets[-1]:
        return None
    query_times = np.maximum(offsets, times[0])
    rotations = Slerp(times, Rotation.from_quat(quats, scalar_first=True))(query_times)
    positions = np.column_stack([np.interp(query_times, times, axis) for axis in xyz.T])
    anchor = np.searchsorted(offsets, 0)
    origin = rotations[anchor].inv()
    positions = origin.apply(positions - positions[anchor])
    return np.column_stack((positions, (origin * rotations).as_quat())).astype(np.float32)


def pose_from_nuplan(conn, token, t0, xyz0):
    anchor = conn.execute('SELECT timestamp FROM lidar_pc WHERE token=?', (bytes.fromhex(token),)).fetchone()
    if anchor != (t0,):
        return None
    rows = conn.execute('''SELECT timestamp,x,y,z,qw,qx,qy,qz FROM ego_pose
        WHERE timestamp BETWEEN ? AND ? ORDER BY timestamp''', (t0 - 1_650_000, t0 + 6_550_000)).fetchall()
    if len(rows) < 2:
        return None
    data = np.asarray(rows)
    times = data[:, 0].astype(np.int64)
    if np.any(np.diff(times) <= 0) or np.any(np.diff(times) > 150_000):
        return None
    at_anchor = np.array([np.interp(t0, times, xyz) for xyz in data[:, 1:4].T])
    if np.linalg.norm(at_anchor - xyz0) > 0.3:
        return None
    return local_trajectory(times, data[:, 1:4], data[:, 4:8], t0)


def prepare_log(rows, output):
    source = rows[0]
    log = source['log_name']
    root = Path(source['sensor_root'])
    with Path(source['raw_path']).open('rb') as stream:
        frames = pickle.load(stream)
    times = np.array([f['timestamp'] for f in frames], dtype=np.int64)
    xyz = np.array([f['ego2global_translation'] for f in frames], dtype=np.float64)
    quats = np.array([f['ego2global_rotation'] for f in frames], dtype=np.float64)
    continuous = np.array([a['sample_next'] == b['token'] and b['sample_prev'] == a['token']
                           for a, b in zip(frames, frames[1:])])
    continuous &= (np.diff(times) > 400_000) & (np.diff(times) < 600_000)
    sensor_roots = (root, Path('/mnt/data/navsim/trainval_full_sensor_blobs/trainval'),
                    Path('/mnt/data/navsim/trainval_full_sensor_blobs'),
                    Path('/mnt/data/navsim/trainval_sensor_blobs_incomplete/trainval'),
                    Path('/mnt/data/navsim/trainval_sensor_blobs_incomplete'),
                    Path('/mnt/data/nuplan-full/full_root/sensor_blobs'))
    needed = {frames[k]['cams'][cam]['data_path'] for row in rows
              for k in range(row['frame_index'] - 3, row['frame_index'] + 1) for cam in set(CAMERAS.values())}
    available = {}
    for sensor_root in sensor_roots:
        for cam in set(CAMERAS.values()):
            for path in (sensor_root / log / cam).glob('*.jpg'):
                available.setdefault(f'{log}/{cam}/{path.name}', str(path))
        if needed <= available.keys():
            break
    databases = [directory / f'{log}.db' for directory in (
        DB_ROOT, Path('/mnt/data/nuplan-full/mini_extra/unzip/data/cache/mini'))]
    databases = [db for db in databases if db.is_file()]
    connections = {}
    prepared, observations, summary = {}, {}, []
    try:
        for row in rows:
            i, token = row['frame_index'], row['token']
            if i < 3 or frames[i]['token'] != token:
                raise ValueError((log, i, token))
            for k in range(i - 3, i + 1):
                if k not in observations:
                    cams = frames[k]['cams']
                    paths = [available.get(cams[c]['data_path']) for c in CAMERAS.values()]
                    intrinsics = np.asarray(cams['CAM_F0']['cam_intrinsic'])
                    observations[k] = (paths, intrinsics[0, 0], intrinsics[0, 2], intrinsics[1, 2], int(times[k]))
            images_present = all(all(observations[k][0]) for k in range(i - 3, i + 1))
            trajectory = None
            source_name = 'navsim_pose'
            end = np.searchsorted(times, times[i] + OFFSETS[-1])
            if end < len(times) and continuous[i - 3:end].all():
                window = slice(i - 3, end + 1)
                trajectory = local_trajectory(times[window], xyz[window], quats[window], times[i])
            for db in databases:
                if trajectory is not None:
                    break
                if db not in connections:
                    connections[db] = sqlite3.connect(db.as_uri() + '?mode=ro&immutable=1', uri=True)
                trajectory = pose_from_nuplan(connections[db], token, int(times[i]), xyz[i])
                source_name = 'nuplan_pose'
            status = 'ready' if images_present and trajectory is not None else 'missing_images' if not images_present else 'missing_future_pose'
            summary.append({k: row[k] for k in ('token', 'split', 'session', 'log_name', 'frame_index')}
                           | {'status': status, 'trajectory_source': source_name if trajectory is not None else None})
            if status == 'ready':
                prepared[i] = trajectory
    finally:
        for conn in connections.values():
            conn.close()
    path = output / f'{log}.pkl'
    temp = path.with_suffix('.tmp')
    with temp.open('wb') as stream:
        pickle.dump((observations, prepared), stream, protocol=5)
    temp.replace(path)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--resume-gaps', action='store_true')
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    output = TASK / 'work' / ('smoke-input' if args.smoke else 'input')
    output.mkdir(parents=True, exist_ok=True)
    contents = DATA.read_bytes()
    data = json.loads(contents)
    groups = defaultdict(list)
    splits = {}
    sessions = {}
    for split in ('TRAIN', 'TUNE', 'TEST'):
        rows = [data['rows'][i] for i in data['indices'][split]]
        sessions[split] = {r['session'] for r in rows}
        splits[split] = {r['token'] for r in rows}
        if len(splits[split]) != len(rows):
            raise ValueError(f'Duplicate token in {split}')
        if split != 'TEST':
            for row in rows[:4] if args.smoke else rows:
                groups[row['log_name']].append(row | {'split': split})
    for a, b in [('TRAIN', 'TUNE'), ('TRAIN', 'TEST'), ('TUNE', 'TEST')]:
        if splits[a] & splits[b] or sessions[a] & sessions[b]:
            raise ValueError(f'Overlapping splits: {a}, {b}')
    official = (TASK / 'configs/navtrain-official.yaml').read_bytes()
    tokens = set(re.findall(rb"'([a-f0-9]{16})'", official))
    if {x.decode() for x in tokens} != splits['TRAIN'] | splits['TUNE']:
        raise ValueError('Local cohort differs from official NAVTRAIN tokens')
    all_rows = []
    if args.resume_gaps:
        prior = json.loads((output / 'manifest.json').read_text())
        redo = {row['log_name'] for row in prior if row['status'] != 'ready'}
        groups = {log: rows for log, rows in groups.items() if log in redo}
        all_rows = [row for row in prior if row['log_name'] not in redo]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for n, rows in enumerate(pool.map(partial(prepare_log, output=output), groups.values()), 1):
            all_rows.extend(rows)
            if n % 50 == 0:
                print(f'Prepared {n}/{len(groups)} logs, {len(all_rows)} scenes', flush=True)
    all_rows.sort(key=lambda row: (row['log_name'], row['frame_index']))
    write_json(output / 'manifest.json', all_rows)
    stats = {split: dict(Counter((r['trajectory_source'] if r['status'] == 'ready' else r['status'])
                                 for r in all_rows if r['split'] == split)) for split in ['TRAIN', 'TUNE']}
    receipt = {'official_sha256': hashlib.sha256(official).hexdigest(), 'source_sha256': hashlib.sha256(contents).hexdigest(),
               'scene_counts': {split: len(tokens) for split, tokens in splits.items()}, 'input_status': stats,
               'manifest_sha256': hashlib.sha256((output / 'manifest.json').read_bytes()).hexdigest()}
    write_json(output / 'summary.json', receipt)
    print(receipt)


if __name__ == '__main__':
    main()
