"""Audit/extract one public recovery shard by original TRAIN session, before scores."""
import datetime
import functools
import hashlib
import json
import pickle
import re
import tarfile
import time
from pathlib import Path

import numpy as np
import yaml
from pyquaternion import Quaternion

ROOT = Path(__file__).resolve().parents[1]
DOWNLOAD = ROOT / 'data/simscale/downloads'
OUT = ROOT / 'data/simscale/metadata_shard0'
REAL_LOGS = Path('/mnt/navsim/trainval_navsim_logs/trainval')
REAL_SENSORS = Path('/mnt/navsim/trainval_sensor_blobs/trainval')
CAMS = ['CAM_F0', 'CAM_B0', 'CAM_L0', 'CAM_R0']

@functools.lru_cache(maxsize=4)
def original(log):
    path = REAL_LOGS / (log + '.pkl')
    with path.open('rb') as handle:
        frames = pickle.load(handle)
    return frames, {f['token']: i for i, f in enumerate(frames)}

def phase(session):
    # Deterministic split before model/teacher results; entire source sessions stay together.
    number = int(hashlib.sha256(('navhard-recovery-pilot-v1:' + session).encode()).hexdigest()[:8], 16)
    return 'dev' if number % 5 == 0 else 'train'

def audit(member, raw, allowed_logs, allowed_tokens):
    frames = pickle.loads(raw)
    assert len(frames) == 12
    current = frames[3]
    log = current['log_name'].rsplit('-', 2)[0]
    source = current['scene_token'].rsplit('-', 1)[0]
    assert log in allowed_logs and source in allowed_tokens, 'not official TRAIN source'
    session = re.sub(r'_\d+_\d+$', '', log)
    ori, lookup = original(log)
    assert source in lookup
    base_tokens = [f['token'].rsplit('-', 1)[0] for f in frames]
    assert all(t in lookup for t in base_tokens), 'unmatched original frame token'
    indices = [lookup[t] for t in base_tokens]
    assert indices == list(range(indices[0], indices[0] + len(frames)))
    assert all(f['log_name'] == current['log_name'] for f in frames)
    assert all(f['scene_token'] == current['scene_token'] for f in frames)
    assert all(f['map_location'] == current['map_location'] == ori[indices[3]]['map_location'] for f in frames)
    timestamps = np.array([f['timestamp'] for f in frames], dtype=np.int64)
    assert np.array_equal(np.diff(timestamps), np.full(11, 500000))
    time_errors = timestamps - np.array([ori[i]['timestamp'] for i in indices])
    positions = np.stack([f['ego2global_translation'] for f in frames])
    dynamics = np.array([f['ego_dynamic_state'] for f in frames])
    assert positions.shape == (12, 3) and dynamics.shape == (12, 4)
    assert np.isfinite(positions).all() and np.isfinite(dynamics).all()
    for f in frames:
        assert np.isfinite(f['ego2global_rotation']).all()
        assert abs(np.linalg.norm(f['ego2global_rotation']) - 1) < 1e-3
        for name in CAMS:
            cam = f['cams'][name]
            for k in ['cam_intrinsic', 'sensor2lidar_rotation', 'sensor2lidar_translation']:
                assert np.isfinite(cam[k]).all()
            assert current['scene_token'] in cam['data_path']
    matching = ori[indices[3]]
    yaw = Quaternion(matching['ego2global_rotation']).yaw_pitch_roll[0]
    offset_global = positions[3, :2] - np.array(matching['ego2global_translation'])[:2]
    c, s = np.cos(yaw), np.sin(yaw)
    offset = np.array([[c, s], [-s, c]]) @ offset_global
    dyaw = Quaternion(current['ego2global_rotation']).yaw_pitch_roll[0] - yaw
    dyaw = float(np.arctan2(np.sin(dyaw), np.cos(dyaw)))
    nominal_camera_paths = {n: str(REAL_SENSORS / matching['cams'][n]['data_path']) for n in CAMS}
    row = {
        'source_kind': 'public_SimScale_recovery_v1.0_round0', 'source_split': 'navtrain',
        'research_split': phase(session), 'parent_log': log, 'parent_session': session,
        'source_train_token': source, 'source_frame_index': lookup[source],
        'scene_id': current['scene_token'], 'token': current['token'], 'stage_id': 1,
        'metadata_path': str(OUT / Path(member.name).name), 'metadata_sha256': hashlib.sha256(raw).hexdigest(),
        'current_index': 3, 'num_history_frames': 4, 'num_future_frames': 8,
        'map_name': current['map_location'], 'roadblock_ids_present': bool(current['roadblock_ids']),
        'nominal_log_path': str(REAL_LOGS / (log + '.pkl')), 'nominal_current_index': indices[3],
        'nominal_token': matching['token'], 'nominal_sensor_root': str(REAL_SENSORS),
        'nominal_current_camera_paths': nominal_camera_paths,
        'nominal_current_cameras_available': all(Path(p).is_file() for p in nominal_camera_paths.values()),
        'synthetic_camera_paths': [{n: f['cams'][n]['data_path'] for n in CAMS} for f in frames[:4]],
        'original_frame_indices': indices, 'max_absolute_timestamp_difference_us': int(np.max(np.abs(time_errors))),
        'current_offset_longitudinal_m': float(offset[0]), 'current_offset_lateral_m': float(offset[1]),
        'current_offset_heading_rad': dyaw, 'current_velocity_acceleration': dynamics[3].tolist(),
        'driving_command': np.asarray(current['driving_command']).tolist(),
        'qualification': 'metadata_only_sensor_decode_and_geometry_scoring_pending',
        'pretraining_exposure': 'unknown; split holds out additional fine-tuning, not original public checkpoint pretraining',
    }
    (OUT / Path(member.name).name).write_bytes(raw)
    return row

def main():
    start = time.monotonic()
    archive = DOWNLOAD / 'simscale_recovery_v1.0-0_meta_datas.tar.gz'
    receipt = json.loads(archive.with_name(archive.name + '.download.json').read_text())
    assert receipt['state'] == 'complete' and receipt['actual_sha256'] == receipt['sha256']
    split_path = ROOT / 'repos/navsim/navsim/planning/script/config/common/train_test_split/scene_filter/navtrain.yaml'
    split = yaml.load(split_path.read_text(), Loader=yaml.CSafeLoader)
    index = json.loads((DOWNLOAD / 'simscale_recovery_v1.0-0_sensor_blobs_hist.json').read_text())
    # Check mirror's index against the independently retrieved fixed HF source.
    canonical = json.loads((ROOT / 'literature/sources/simscale_round0_hist_index.json').read_text())
    assert index == canonical
    wanted = set(index['simscale_recovery_v1.0-0_sensor_blobs_hist_0'])
    OUT.mkdir(parents=True, exist_ok=False)
    rows, errors, found = [], [], set()
    with tarfile.open(archive, 'r|gz') as tar:
        for member in tar:
            if not member.isfile() or not member.name.endswith('.pkl'):
                continue
            scene_id = Path(member.name).stem.rsplit('-', 2)
            scene_id = '-'.join(scene_id[-2:])
            if scene_id not in wanted:
                continue
            assert scene_id not in found
            found.add(scene_id)
            try:
                rows.append(audit(member, tar.extractfile(member).read(), set(split['log_names']), set(split['tokens'])))
            except Exception as exc:
                errors.append({'member': member.name, 'scene_id': scene_id, 'error': repr(exc)})
            if len(found) % 100 == 0:
                print(json.dumps({'found': len(found), 'qualified_metadata': len(rows), 'errors': len(errors)}), flush=True)
    counts = {p: sum(x['research_split'] == p for x in rows) for p in ['train', 'dev']}
    sessions = {p: sorted(set(x['parent_session'] for x in rows if x['research_split'] == p)) for p in counts}
    assert not set(sessions['train']) & set(sessions['dev'])
    result = {
        'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'status': 'metadata_audited_sensors_pending', 'rows': sorted(rows, key=lambda x: x['scene_id']),
        'requested': len(wanted), 'found': len(found), 'missing': sorted(wanted - found), 'errors': errors,
        'split_counts': counts, 'split_sessions': sessions,
        'nominal_current_cameras_available': sum(x['nominal_current_cameras_available'] for x in rows),
        'split_source': str(split_path), 'data_archive_sha256': receipt['sha256'],
        'split_rule': 'sha256(navhard-recovery-pilot-v1: + entire original session), first 32 bits mod 5 == 0 => dev',
        'test_data_used': False, 'gpu_hours': 0, 'wall_seconds': time.monotonic() - start,
    }
    path = ROOT / 'data/manifests/simscale_shard0_metadata.json'
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k not in ['rows', 'split_sessions', 'errors']}), flush=True)

if __name__ == '__main__':
    main()
