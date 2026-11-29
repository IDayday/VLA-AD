"""CPU checks of grounded dynamic-history coverage before rendering TRAIN data.

This detects known annotation/asset holes; it cannot prove photographic fidelity.
It never fills missing tracks by extrapolation or uses a learned planner score.
"""
import argparse
import json
import os
import pickle
from pathlib import Path
import time

os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np
import torch
from pyquaternion import Quaternion

ROOT = Path(__file__).resolve().parents[1]


def rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def inspect(scene_path, asset_root):
    scene = pickle.load(open(scene_path, 'rb'))
    sid = scene['id']
    frames = [scene['metadata']['openscene_data_infos_dict'][token]
              for token in scene['metadata']['nuplan_lidar_pc_tokens']]
    assert len(frames) >= 12
    asset_path = Path(asset_root) / sid / 'background' / (sid + '.ckpt')
    asset = torch.load(asset_path, map_location='cpu', weights_only=False)
    history_times = np.array([f['timestamp'] for f in frames[:4]], dtype=np.int64)
    recon_origin = np.asarray(asset['background']['config']['recon2world_translation'])
    if 'digitaltwin_recon2world_translation' in scene['metadata']:
        assert np.max(np.abs(recon_origin - np.asarray(scene['metadata']['digitaltwin_recon2world_translation']))) < 1e-8
    source_origin = -np.asarray(scene['metadata']['old_origin_in_current_coordinate'])
    problems, records = [], []
    asset_tokens = set()
    for name, part in asset.items():
        if name in ['background', 'skybox']:
            continue
        token = name.split('_')[-1]
        asset_tokens.add(token)
        positions = np.asarray(part['state_dict'].get('instance_trans'))
        if positions.ndim == 1:
            records.append({'token': token, 'static_asset': True})
            continue
        positions = positions.squeeze()
        times = np.asarray(part['config']['log_timestamps']).reshape(-1)
        indices = [int(np.argmin(np.abs(times - t))) for t in history_times]
        timing = [int(abs(times[j] - t)) for j, t in zip(indices, history_times)]
        asset_valid = [bool(positions[j, 2] < 1000) for j in indices]
        track = scene['object_track'].get(token)
        track_valid = ([bool(np.asarray(v).item()) for v in track['state']['valid'][:4]]
                       if track is not None else [False] * 4)
        record = {'token': token, 'static_asset': False, 'asset_valid_history': asset_valid,
                  'source_valid_history': track_valid, 'nearest_timestamp_error_us': timing}
        if any(asset_valid) and not all(asset_valid):
            problems.append({'kind': 'partial_dynamic_asset_history', 'token': token})
        if any(track_valid) and not all(track_valid):
            problems.append({'kind': 'partial_dynamic_source_history', 'token': token})
        if asset_valid != track_valid:
            problems.append({'kind': 'asset_source_validity_disagreement', 'token': token})
        if max(timing) > 50000:
            problems.append({'kind': 'asset_timestamp_misalignment', 'token': token})
        if track is not None:
            residuals = []
            for i, valid in enumerate(track_valid):
                if not valid:
                    continue
                anns = frames[i]['anns']
                if token not in anns['track_tokens']:
                    problems.append({'kind': 'valid_track_without_annotation', 'token': token, 'frame': i})
                    continue
                j = anns['track_tokens'].index(token)
                yaw = Quaternion(frames[i]['ego2global_rotation']).yaw_pitch_roll[0]
                world = np.asarray(anns['gt_boxes'][j, :2]) @ rotation(yaw).T + np.asarray(frames[i]['ego2global_translation'][:2])
                track_world = np.asarray(track['state']['position'][i])[:2] + source_origin
                residuals.append(float(np.linalg.norm(world - track_world)))
            record['annotation_track_xy_residuals_m'] = residuals
            # Raw annotations undergo the official planar projection, while
            # scenario conversion may include 3D tilt; report, do not conceal it.
        records.append(record)
    missing_moving = []
    for i, frame in enumerate(frames[:4]):
        anns = frame['anns']
        for j, token in enumerate(anns['track_tokens']):
            if str(anns['gt_names'][j]) not in ['vehicle', 'pedestrian', 'bicycle']:
                continue
            speed = float(np.linalg.norm(anns['gt_velocity_3d'][j, :2]))
            distance = float(np.linalg.norm(anns['gt_boxes'][j, :2]))
            if speed > 0.5 and distance <= 60.0 and token not in asset_tokens:
                missing_moving.append({'frame': i, 'token': token, 'speed_mps': speed, 'range_m': distance})
    if missing_moving:
        problems.append({'kind': 'moving_annotation_without_individual_asset', 'instances': missing_moving})
    return {'scene_id': sid, 'scene_path': str(scene_path), 'asset_root': str(asset_root),
            'asset_path': str(asset_path), 'status': 'qualified_known_coverage' if not problems else 'rejected_known_history_gap',
            'problems': problems, 'dynamic_assets': records,
            'history_timestamp_max_grid_error_us': int(np.max(np.abs(history_times - (history_times[3] + np.arange(-3, 1) * 500000)))),
            'recon_origin': recon_origin.tolist(),
            'scope': 'Known source/asset coverage only, not proof that all photographed objects are reconstructed',
            'selection_uses_planner_outputs': False}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--index', type=Path, required=True)
    p.add_argument('--asset-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    assert not args.output.exists()
    torch.set_num_threads(1)
    start = time.monotonic()
    rows = json.loads(args.index.read_text())
    records = [inspect(row['path'], args.asset_root) for row in rows]
    report = {'status': 'complete', 'records': records,
              'qualified_scene_ids': [r['scene_id'] for r in records if r['status'] == 'qualified_known_coverage'],
              'gpu_hours': 0, 'test_data_used': False, 'seconds': time.monotonic() - start}
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != 'records'}))


if __name__ == '__main__':
    main()
