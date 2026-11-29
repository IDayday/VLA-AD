"""Build render-only TRAIN scene descriptions from each acquired asset itself.

Calibrated body library and intrinsics come from that asset's video metadata;
fixed physical extrinsics and states come from the matching raw NAVSIM log.
These descriptors are not complete WorldEngine traffic-simulation scenarios.
"""
import argparse
import copy
import functools
import json
import pickle
import re
from pathlib import Path
import time
import traceback

import numpy as np
import yaml
from pyquaternion import Quaternion
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from prepare_simscale_manifest import phase
from worldengine_geometry import world_annotations, rotation

ROOT = Path(__file__).resolve().parents[1]
LOGS = Path('/mnt/navsim/trainval_navsim_logs/trainval')
SENSORS = Path('/mnt/navsim/trainval_sensor_blobs/trainval')


@functools.lru_cache(maxsize=4)
def raw_log(name):
    frames = pickle.load(open(LOGS / (name + '.pkl'), 'rb'))
    return frames, {f['token']: i for i, f in enumerate(frames)}


def build(directory, output, allowed_logs, allowed_tokens):
    sid = directory.name
    log, token = sid.rsplit('-', 1)
    assert log in allowed_logs and token in allowed_tokens, 'Source is not an official TRAIN log/token'
    full, lookup = raw_log(log)
    current = lookup[token]
    assert current >= 3 and current + 9 <= len(full), 'Missing complete four-history/eight-future raw window'
    frames = copy.deepcopy(full[current - 3:current + 9])
    times = np.array([f['timestamp'] for f in frames], dtype=np.int64)
    error = int(np.max(np.abs(times - (times[3] + np.arange(-3, 9) * 500000))))
    assert error <= 50000, 'Source window is not a continuous native 2Hz window'
    video_path = directory / 'video_scene_dict.pkl'
    videos = pickle.load(video_path.open('rb'))
    matches = [v for v in videos.values() if v['log_name'] == log]
    assert len(matches) == 1, 'Asset video metadata must have exactly one matching source log'
    video = matches[0]
    video_frames = video['frame_infos']
    video_lookup = {f['token']: f for f in video_frames}
    assert len(video_lookup) == len(video_frames), 'Duplicate asset video tokens'
    for f in frames[:4]:
        vf = video_lookup[f['token']]
        assert vf['timestamp'] == f['timestamp'], 'Asset/source history timestamp mismatch at ' + f['token']
        assert not vf['skipped'], 'Asset marks source history frame skipped: ' + f['token']
        assert all(vf['cams'][name]['valid'] for name in ['CAM_F0', 'CAM_B0', 'CAM_L0', 'CAM_R0']), 'Invalid required history camera at ' + f['token']
    cameras = {}
    calibration_frame = next(f for f in video_frames if not f['skipped'])
    for name, cam in frames[3]['cams'].items():
        raw = np.eye(4)
        raw[:3, :3] = cam['sensor2lidar_rotation']
        raw[:3, 3] = cam['sensor2lidar_translation']
        cam2ego = np.asarray(frames[3]['lidar2ego']) @ raw
        for f in frames:
            fc = f['cams'][name]
            check = np.eye(4)
            check[:3, :3] = fc['sensor2lidar_rotation']
            check[:3, 3] = fc['sensor2lidar_translation']
            assert np.max(np.abs(np.asarray(f['lidar2ego']) @ check - cam2ego)) < 1e-8
        # This follows the current official converter's preference for the
        # acquired reconstruction calibration, with a fixed physical camera rig.
        cp = calibration_frame['cams'][name]['colmap_param']
        K, distortion = np.asarray(cp['cam_intrinsic']), np.asarray(cp['distortion'])
        for f in video_frames:
            if not f['skipped'] and f['cams'][name]['valid']:
                fc = f['cams'][name]['colmap_param']
                assert np.max(np.abs(np.asarray(fc['cam_intrinsic']) - K)) < 1e-8
                assert np.max(np.abs(np.asarray(fc['distortion']) - distortion)) < 1e-8
        cameras[name] = {'channel': name, 'sensor2ego_rotation': Quaternion(matrix=cam2ego[:3, :3]).elements,
                         'sensor2ego_translation': cam2ego[:3, 3], 'intrinsic': K,
                         'distortion': distortion, 'height': 1080, 'width': 1920}
    params = get_pacifica_parameters()
    first_yaw = Quaternion(frames[0]['ego2global_rotation']).yaw_pitch_roll[0]
    origin = np.asarray(frames[0]['ego2global_translation'][:2]) + params.rear_axle_to_center * np.array([np.cos(first_yaw), np.sin(first_yaw)])
    tracks = {}
    names = {'vehicle': 'VEHICLE', 'pedestrian': 'PEDESTRIAN', 'bicycle': 'CYCLIST',
             'traffic_cone': 'TRAFFIC_CONE', 'barrier': 'TRAFFIC_BARRIER', 'czone_sign': 'TRAFFIC_SIGN',
             'generic_object': 'OTHER'}

    def add_track(token, kind):
        if token not in tracks:
            tracks[token] = {'type': kind, 'metadata': {'type': kind, 'track_length': 12, 'object_id': token},
                             'state': {'position': np.zeros((12, 3)), 'heading': np.zeros(12),
                                       'velocity': np.zeros((12, 2)), 'valid': np.zeros(12, dtype=bool),
                                       'length': np.zeros(12), 'width': np.zeros(12), 'height': np.zeros(12)}}
        return tracks[token]['state']

    for i, frame in enumerate(frames):
        world = world_annotations(frame)
        for j, actor in enumerate(world['track_tokens']):
            state = add_track(actor, names[str(world['gt_names'][j])])
            box = world['gt_boxes'][j]
            state['position'][i, :2] = box[:2] - origin
            state['heading'][i] = box[6]
            state['velocity'][i] = world['gt_velocity_3d'][j, :2]
            state['valid'][i] = True
            for k, value in zip(['length', 'width', 'height'], box[3:6]):
                state[k][i] = value
        yaw = Quaternion(frame['ego2global_rotation']).yaw_pitch_roll[0]
        ego = add_track('ego', 'VEHICLE')
        ego['position'][i, :2] = np.asarray(frame['ego2global_translation'][:2]) + params.rear_axle_to_center * np.array([np.cos(yaw), np.sin(yaw)]) - origin
        ego['heading'][i] = yaw
        ego['velocity'][i] = np.asarray(frame['ego_dynamic_state'][:2]) @ rotation(yaw).T
        ego['valid'][i] = True
        for k in ['length', 'width', 'height']:
            ego[k][i] = getattr(params, k)
    description = {'id': sid, 'name': sid, 'dataset': 'asset_local_render_only', 'map': frames[3]['map_location'],
        'token': sid, 'log_length': 12, 'sample_rate': 10, 'base_timestamp': int(times[0]),
        'metadata': {'nuplan_lidar_pc_tokens': [f['token'] for f in frames],
                     'openscene_data_infos_dict': {f['token']: f for f in frames},
                     'old_origin_in_current_coordinate': -origin,
                     'digitaltwin_asset_id': sid,
                     'digitaltwin_ego2globals': [f['ego2global'] for f in video_frames],
                     'digitaltwin_library_frame_tokens': [f['token'] for f in video_frames],
                     'digitaltwin_library_skipped': [bool(f['skipped']) for f in video_frames],
                     'digitaltwin_recon2world_translation': np.asarray(video['global2world_translation']),
                     'calibration_source': str(video_path.resolve()),
                     'camera_convention': 'Synchronous fixed physical rig, acquired-asset COLMAP intrinsics/distortion; no exact asynchronous archived-camera replay claim',
                     'track_convention': 'Official NAVSIM planar annotation projection; z is unused in this render-only descriptor'},
        'cameras': cameras, 'lidar': {'channel': 'LIDAR_TOP', 'sensor2ego_rotation': np.array([1., 0., 0., 0.]),
                                    'sensor2ego_translation': np.zeros(3)},
        'object_track': tracks, 'sdc_id': 'ego'}
    path = output / (sid + '.pkl')
    with path.open('wb') as f:
        pickle.dump(description, f)
    session = re.sub(r'_\d+_\d+$', '', log)
    return {'scene_id': sid, 'path': str(path.resolve()), 'asset_root': str(directory.parent.resolve()),
            'source_kind': 'asset_local_render_only', 'source_train_token': token,
            'official_navtrain_membership': True, 'parent_log': log, 'parent_session': session,
            'research_split': phase(session), 'map_name': frames[3]['map_location'],
            'source_log_path': str(LOGS / (log + '.pkl')), 'source_current_index': current,
            'timestamp_grid_max_error_us': error, 'body_library_poses': len(video_frames),
            'source_reference_images_complete': all((SENSORS / f['cams'][n]['data_path']).is_file()
                for f in frames[:4] for n in ['CAM_F0', 'CAM_B0', 'CAM_L0', 'CAM_R0']),
            'calibration_source': str(video_path.resolve()), 'camera_convention': description['metadata']['camera_convention']}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--asset-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    split = yaml.load((ROOT / 'repos/navsim/navsim/planning/script/config/common/train_test_split/scene_filter/navtrain.yaml').read_text(), Loader=yaml.CSafeLoader)
    logs, tokens = set(split['log_names']), set(split['tokens'])
    start = time.monotonic()
    rows, rejected = [], []
    for directory in sorted(args.asset_root.iterdir()):
        if not directory.is_dir():
            continue
        try:
            rows.append(build(directory, args.output, logs, tokens))
        except Exception as error:
            rejected.append({'scene_id': directory.name, 'reason': repr(error), 'traceback': traceback.format_exc()})
    (args.output / 'index.json').write_text(json.dumps(rows, indent=2))
    summary = {'status': 'complete', 'records': len(rows), 'rejected': rejected,
        'split_counts': {s: sum(r['research_split'] == s for r in rows) for s in ['train', 'dev']},
        'split_sessions': {s: sorted({r['parent_session'] for r in rows if r['research_split'] == s}) for s in ['train', 'dev']},
        'gpu_hours': 0, 'test_data_used': False, 'seconds': time.monotonic() - start}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
