"""Search front-camera pose matches in every nuScenes scene of the same log."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from audit_hugsim_nuscenes_calibration import ROOT, NUSC, rows, pose


def main():
    scenes=json.loads((NUSC/'scene.json').read_text())
    nominal=next(x for x in scenes if x['name']=='scene-0071')
    same={x['token']:x['name'] for x in scenes if x['log_token']==nominal['log_token']}
    samples={x['token']:x for x in json.loads((NUSC/'sample.json').read_text()) if x['scene_token'] in same}
    sensors={x['token']:x for x in json.loads((NUSC/'sensor.json').read_text())}
    calibrations={x['token']:x for x in json.loads((NUSC/'calibrated_sensor.json').read_text())}
    data=[x for x in rows(NUSC/'sample_data.json') if x['sample_token'] in samples and sensors[calibrations[x['calibrated_sensor_token']]['sensor_token']]['channel']=='CAM_FRONT']
    need={x['ego_pose_token'] for x in data}
    poses={x['token']:x for x in rows(NUSC/'ego_pose.json') if x['token'] in need}
    if len(poses)!=len(need): raise ValueError('missing ego poses')
    camera=[]
    for x in data:
        e=poses[x['ego_pose_token']]; c=calibrations[x['calibrated_sensor_token']]
        camera.append(pose(e['rotation'],e['translation'])@pose(c['rotation'],c['translation']))
    camera=np.stack(camera)
    meta=json.loads((ROOT/'data/hugsim/native_scene0071/scene-0071/meta_data.json').read_text())
    w=np.linalg.inv(np.asarray(meta['inv_pose'])); frames=[x for x in meta['frames'] if '/CAM_FRONT/' in x['rgb_path']]
    result=[]
    for i in [0,30,90,150,179]:
        a=w@np.asarray(frames[i]['camtoworld']); distances=np.linalg.norm(camera[:,:3,3]-a[:3,3],axis=1)
        # Global rigid rotation distance by trace; no guessed temporal association.
        relative=np.einsum('ij,njk->nik',a[:3,:3].T,camera[:,:3,:3]); cos=np.clip((np.trace(relative,axis1=1,axis2=2)-1)/2,-1,1); angle=np.degrees(np.arccos(cos))
        k=int(np.argmin(distances+0.02*angle)); sd=data[k]; sample=samples[sd['sample_token']]
        result.append(dict(frame=i, metadata_time_s=frames[i]['timestamp'], nearest_scene=same[sample['scene_token']], source_token=sd['token'], source_timestamp=sd['timestamp'], camera_position_error_m=float(distances[k]), camera_rotation_error_deg=float(angle[k])))
    output=dict(scope='same-log nearest camera poses, no temporal alignment or independent frame verification', log_token=nominal['log_token'], source_scenes=sorted(same.values()), front_records=len(data), matches=result)
    path=ROOT/'operations/hugsim_nuscenes_calibration_20261125/SAME_LOG_AUDIT.json';path.write_text(json.dumps(output,indent=2)+'\n');print(json.dumps(output,indent=2))


if __name__=='__main__': main()
