"""Locate HUGSIM origin against local nuScenes ego XY; an investigative check."""
import heapq
import json
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from audit_hugsim_nuscenes_calibration import ROOT, NUSC, rows, pose, delta


def main():
    meta=json.loads((ROOT/'data/hugsim/native_scene0071/scene-0071/meta_data.json').read_text())
    cfg=yaml.safe_load((ROOT/'repos/HUGSIM/configs/sim/nuscenes_camera.yaml').read_text())['cams']['CAM_FRONT']['extrinsics']
    camera_from_ego=np.eye(4)
    camera_from_ego[:3,:3]=Rotation.from_euler('XYZ',cfg['v2c_rot'],degrees=True).as_matrix()
    camera_from_ego[:3,3]=cfg['v2c_trans']
    target=np.linalg.inv(np.asarray(meta['inv_pose'])) @ camera_from_ego
    nearest=[]
    for row in rows(NUSC/'ego_pose.json'):
        xy=np.asarray(row['translation'][:2]); dist=float(np.linalg.norm(target[:2,3]-xy))
        entry=(-dist,row['token'],row)
        if len(nearest)<20: heapq.heappush(nearest,entry)
        elif entry>nearest[0]: heapq.heapreplace(nearest,entry)
    wanted={entry[1] for entry in nearest}
    sensor_data={x['ego_pose_token']:x for x in rows(NUSC/'sample_data.json') if x['ego_pose_token'] in wanted}
    samples={s['token']:s for s in json.loads((NUSC/'sample.json').read_text())}
    scenes={s['token']:s for s in json.loads((NUSC/'scene.json').read_text())}
    checks=[]
    for neg,token,ep in sorted(nearest,reverse=True):
        sd=sensor_data.get(token); sample=samples.get(sd['sample_token']) if sd else None
        scene=scenes.get(sample['scene_token']) if sample else None
        e=pose(ep['rotation'],ep['translation']); tr,rot=delta(target,e)
        checks.append(dict(ego_pose_token=token, xy_distance_m=-neg, position_3d_distance_m=tr, rotation_difference_deg=rot, source_timestamp=ep['timestamp'], scene=scene['name'] if scene else None, sensor_file=sd['filename'] if sd else None))
    report=dict(scope='XY nearest source poses across trainval only; configured transform used as hypothesis; does not identify asset provenance by itself', target_global_ego_transform=target.tolist(), candidates=checks)
    out=ROOT/'operations/hugsim_nuscenes_calibration_20261125/ORIGIN_NEAREST_XY_AUDIT.json';out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__': main()
