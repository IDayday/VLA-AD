"""TRAIN-only temporal/actor preflight for a 4s rollout followed by 4s recovery.

This is a source-asset availability screen, not visual or simulation acceptance.
"""
import argparse
import collections
import functools
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch

CAMERAS = ['CAM_F0', 'CAM_B0', 'CAM_L0', 'CAM_R0']


@functools.lru_cache(maxsize=3)
def load_log(path):
    return pickle.load(open(path, 'rb'))


def audit(row):
    assert row['research_split'] == 'train' and row['official_navtrain_membership']
    full = load_log(row['source_log_path'])
    current = row['source_current_index']
    assert full[current]['token'] == row['source_train_token']
    problems = []
    if current < 3 or current + 16 >= len(full):
        return {'scene_id': row['scene_id'], 'status': 'insufficient_raw_interval'}
    frames = full[current - 3:current + 17]
    assert len(frames) == 20
    times = np.asarray([f['timestamp'] for f in frames], dtype=np.int64)
    error = int(np.max(np.abs(times - (times[3] + np.arange(-3, 17) * 500000))))
    if error > 50000:
        problems.append({'kind': 'raw_timestamp_gap', 'max_error_us': error})
    videos = pickle.load(open(row['calibration_source'], 'rb'))
    video = next(v for v in videos.values() if v['log_name'] == row['parent_log'])
    lookup = {f['token']: f for f in video['frame_infos']}
    invalid_frames = []
    for i, f in enumerate(frames):
        vf = lookup.get(f['token'])
        if vf is None or vf['timestamp'] != f['timestamp'] or vf['skipped'] or not all(vf['cams'][c]['valid'] for c in CAMERAS):
            invalid_frames.append(i)
    if invalid_frames:
        problems.append({'kind': 'missing_or_invalid_reconstruction_frame', 'indices': invalid_frames})
    asset_path = Path(row['asset_root']) / row['scene_id'] / 'background' / (row['scene_id'] + '.ckpt')
    asset = torch.load(asset_path, map_location='cpu', weights_only=False)
    assets = {k.split('_')[-1]: v for k, v in asset.items() if k not in ['background', 'skybox']}
    annotations = [{str(t): j for j, t in enumerate(f['anns']['track_tokens'])} for f in frames]
    moving_vehicles, missing = set(), []
    for i, f in enumerate(frames):
        anns = f['anns']
        for token, j in annotations[i].items():
            kind = str(anns['gt_names'][j])
            speed = float(np.linalg.norm(anns['gt_velocity_3d'][j, :2]))
            distance = float(np.linalg.norm(anns['gt_boxes'][j, :2]))
            if kind in ['vehicle', 'pedestrian', 'bicycle'] and speed > .5 and distance <= 60:
                if token not in assets:
                    missing.append({'frame': i, 'token': token, 'kind': kind})
                elif kind == 'vehicle':
                    moving_vehicles.add(token)
    if missing:
        problems.append({'kind': 'moving_annotation_without_individual_asset', 'instances': missing})
    for token, part in assets.items():
        positions = np.asarray(part['state_dict']['instance_trans'])
        if positions.ndim == 1:
            continue
        positions = positions.squeeze()
        atimes = np.asarray(part['config']['log_timestamps']).reshape(-1)
        indices = [int(np.argmin(np.abs(atimes - t))) for t in times]
        valid = [bool(positions[j, 2] < 1000) for j in indices]
        source_valid = [token in a for a in annotations]
        timing = max(int(abs(atimes[j] - t)) for j, t in zip(indices, times))
        if timing > 50000:
            problems.append({'kind': 'dynamic_asset_temporal_gap', 'token': token, 'max_error_us': timing})
        if valid != source_valid:
            problems.append({'kind': 'dynamic_asset_source_presence_disagreement', 'token': token,
                             'asset_valid': valid, 'source_valid': source_valid})
    return {'scene_id': row['scene_id'], 'parent_session': row['parent_session'],
        'source_row': row, 'status': 'temporal_known_actor_screen_passed' if not problems else 'rejected',
        'problems': problems, 'raw_frames': 20, 'raw_timestamp_grid_error_us': error,
        'relative_interval_s': [-1.5, 8.0], 'source_moving_vehicle_assets': sorted(moving_vehicles),
        'source_moving_vehicle_asset_count': len(moving_vehicles),
        'asset_path': str(asset_path), 'visual_or_interaction_approved': False}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source-map-pair', nargs=2, action='append', required=True, metavar=('INDEX', 'MAP_REPORT'))
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    assert not args.output.exists()
    torch.set_num_threads(1)
    start, rows, seen = time.monotonic(), [], set()
    for index, map_path in args.source_map_pair:
        report = json.loads(Path(map_path).read_text())
        assert report['test_data_used'] is False
        allowed = set(report['passed_scene_ids'])
        for row in json.loads(Path(index).read_text()):
            if row['scene_id'] not in allowed:
                continue
            assert row['scene_id'] not in seen
            seen.add(row['scene_id'])
            rows.append(audit(row))
    passed = [r for r in rows if r['status'] == 'temporal_known_actor_screen_passed']
    result = {'status': 'complete_source_preflight', 'test_data_used': False, 'gpu_hours': 0,
        'source_count': len(rows), 'temporal_known_actor_passed': len(passed),
        'with_moving_vehicle_asset': [r['scene_id'] for r in passed if r['source_moving_vehicle_asset_count'] > 0],
        'reason_counts': dict(collections.Counter(p['kind'] for r in rows for p in r.get('problems', []))),
        'records': rows, 'seconds': time.monotonic() - start,
        'scope': 'Raw20frame and reconstruction/dynamic-asset availability only. Numeric map gate was original4s and must be redone for actual8s paths. No images rendered/reviewed, no new poses or traffic simulated, no per-actor geometric fidelity approval.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != 'records'}))


if __name__ == '__main__':
    main()
