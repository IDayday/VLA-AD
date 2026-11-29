"""Compare HUGSIM camera rig/trajectory with local nuScenes scene metadata.

Streams large nuScenes JSON tables without loading them into memory. Only
scene-0071 records are considered. Read-only on inputs, CPU only. This audit
does not certify NAVSIM rear-axle conventions or qualify generated data.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path('/mnt/project/navhard-recovery-research-20261124T170555Z')
NUSC = Path('/mnt/project/datasets/nuscenes-v1.0-trainval/v1.0-trainval')
OUT = ROOT / 'operations/hugsim_nuscenes_calibration_20261125'


def rows(path):
    # Official files use one root-level object per multi-line record; there are
    # no nested objects in the two tables streamed here.
    with path.open() as inp:
        record = []
        for line in inp:
            if not record:
                if line.strip() == '{':
                    record.append(line)
            else:
                if line.strip() in ('},', '}'):
                    record.append('}')
                    yield json.loads(''.join(record))
                    record = []
                else:
                    record.append(line)
        if record:
            raise ValueError(f'incomplete JSON record in {path}')


def pose(rotation, translation):
    q = np.asarray(rotation)
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
    m[:3, 3] = translation
    return m


def delta(a, b):
    d = np.linalg.inv(a) @ b
    return float(np.linalg.norm(d[:3, 3])), float(np.degrees(Rotation.from_matrix(d[:3, :3]).magnitude()))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scene = next(s for s in json.loads((NUSC/'scene.json').read_text()) if s['name'] == 'scene-0071')
    samples = {s['token']:s for s in json.loads((NUSC/'sample.json').read_text()) if s['scene_token'] == scene['token']}
    sensors = {s['token']:s for s in json.loads((NUSC/'sensor.json').read_text())}
    calibrated = {s['token']:s for s in json.loads((NUSC/'calibrated_sensor.json').read_text())}
    sensor_data = [r for r in rows(NUSC/'sample_data.json') if r['sample_token'] in samples and sensors[calibrated[r['calibrated_sensor_token']]['sensor_token']]['channel'] == 'CAM_FRONT']
    tokens = {r['ego_pose_token'] for r in sensor_data}
    poses = {r['token']:r for r in rows(NUSC/'ego_pose.json') if r['token'] in tokens}
    if not sensor_data or len(poses) != len(tokens):
        raise ValueError('missing source camera or ego pose records')
    source = []
    for sd in sensor_data:
        ep = poses[sd['ego_pose_token']]
        cal = calibrated[sd['calibrated_sensor_token']]
        source.append((sd, pose(ep['rotation'], ep['translation']), pose(cal['rotation'],cal['translation'])))
    source.sort(key=lambda x:x[0]['timestamp'])
    meta = json.loads((ROOT/'data/hugsim/native_scene0071/scene-0071/meta_data.json').read_text())
    global_from_local = np.linalg.inv(np.asarray(meta['inv_pose']))
    frames = [f for f in meta['frames'] if '/CAM_FRONT/' in f['rgb_path']]
    checks = []
    for i in [0, 30, 90, 150, len(frames)-1]:
        global_camera = global_from_local @ np.asarray(frames[i]['camtoworld'])
        distances = [delta(global_camera, ego @ cam) for _,ego,cam in source]
        k = min(range(len(source)), key=lambda n: distances[n][0] + distances[n][1]*0.02)
        sd, ego, cam = source[k]
        trans_err, rot_err = distances[k]
        local_ego = np.asarray(meta['inv_pose']) @ ego
        inferred_ego = np.asarray(frames[i]['camtoworld']) @ np.linalg.inv(cam)
        ego_error = delta(local_ego,inferred_ego)
        checks.append(dict(frame=i, metadata_time_s=frames[i]['timestamp'], source_token=sd['token'], source_timestamp=sd['timestamp'], source_is_key_frame=sd['is_key_frame'], camera_position_error_m=trans_err, camera_rotation_error_deg=rot_err, recovered_ego_position_error_m=ego_error[0], recovered_ego_rotation_error_deg=ego_error[1], calibrated_sensor_token=sd['calibrated_sensor_token']))
    result = dict(scene='scene-0071', scene_token=scene['token'], train_split_verification='scene is in nuScenes official train split as separately documented; here matched by scene token', nuscenes_scene_samples=len(samples), front_sample_data_count=len(sensor_data), hugsim_front_frames=len(frames), checks=checks, scope='five nearest pose matches only; no assumption that NAVSIM rear axle equals nuScenes ego origin; no train-data acceptance', input_meta=str(ROOT/'data/hugsim/native_scene0071/scene-0071/meta_data.json'), source_metadata=str(NUSC))
    p=OUT/'CALIBRATION_AUDIT.json'; p.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2), flush=True)


if __name__ == '__main__':
    main()
