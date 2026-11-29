"""Held-out LiDAR-to-Gaussian proximity under fixed camera-fit transforms.

This measures point-to-center proximity, not calibrated geometry or safety.
No LiDAR data are used to choose any transform in this script.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from audit_hugsim_nuscenes_calibration import ROOT, NUSC, rows, pose


def main():
    scene=next(x for x in json.loads((NUSC/'scene.json').read_text()) if x['name']=='scene-0071')
    samples={x['token']:x for x in json.loads((NUSC/'sample.json').read_text()) if x['scene_token']==scene['token']}
    sensors={x['token']:x for x in json.loads((NUSC/'sensor.json').read_text())}; cal={x['token']:x for x in json.loads((NUSC/'calibrated_sensor.json').read_text())}
    lidar=[x for x in rows(NUSC/'sample_data.json') if x['sample_token'] in samples and sensors[cal[x['calibrated_sensor_token']]['sensor_token']]['channel']=='LIDAR_TOP']; lidar.sort(key=lambda x:x['timestamp'])
    meta=json.loads((ROOT/'data/hugsim/native_scene0071/scene-0071/meta_data.json').read_text()); frames=[x for x in meta['frames'] if '/CAM_FRONT/' in x['rgb_path']]
    alignment=json.loads((ROOT/'operations/hugsim_nuscenes_calibration_20261125/RIGID_TIME_ALIGNMENT_AUDIT_v2.json').read_text()); si=alignment['exploratory_similarity_fit']; t0=alignment['first_source_timestamp']; ltimes=np.array([x['timestamp'] for x in lidar])
    picked=[]
    for i in (130,144,160):
        target=t0+int((frames[i]['timestamp']+si['offset_s'])*1e6); sd=lidar[int(np.argmin(np.abs(ltimes-target)))]; picked.append((i,target,sd))
    wanted={x[2]['ego_pose_token'] for x in picked}; egos={x['token']:x for x in rows(NUSC/'ego_pose.json') if x['token'] in wanted}
    assert len(egos)==len(wanted)
    scans=[]
    dataset=NUSC.parent
    for frame,target,sd in picked:
        e=egos[sd['ego_pose_token']]; c=cal[sd['calibrated_sensor_token']]; mat=pose(e['rotation'],e['translation'])@pose(c['rotation'],c['translation'])
        path=dataset/sd['filename']; points=np.fromfile(path,dtype=np.float32).reshape(-1,5)[:,:3].astype(np.float64)
        mask=(points[:,0]>4)&(points[:,0]<35)&(np.abs(points[:,1])<18)&(points[:,2]>-2.5)&(points[:,2]<4)&(np.linalg.norm(points,axis=1)<40)
        points=points[mask]@mat[:3,:3].T+mat[:3,3]; assert len(points)>1000
        scans.append(dict(frame=frame,source_token=sd['token'],source_file=str(path),time_gap_s=abs(sd['timestamp']-target)/1e6,points=points))
    model=ROOT/'data/hugsim/native_scene0071/scene-0071/scene.pth';params,iteration=torch.load(model,map_location='cpu',weights_only=False)
    xyz=params[1].detach().numpy().astype(np.float64); opacity=1/(1+np.exp(-np.clip(params[7].detach().numpy().reshape(-1),-50,50))); keep=opacity>0.5;xyz=xyz[keep];del params
    base=np.linalg.inv(np.asarray(meta['inv_pose'])); global_xyz=xyz@base[:3,:3].T+base[:3,3]
    obs=np.stack([base@np.asarray(x['camtoworld']) for x in frames]); anchor=obs[:120,:3,3].mean(0)
    rr=np.array(si['world_rotation']);tt=np.array(si['world_translation']);anchor_target=si['scale']*(rr@anchor)+tt
    if '--cache-only' in sys.argv:
        out=ROOT/'operations/hugsim_nuscenes_calibration_20261125/LIDAR_GEOMETRY_ANALYSIS_CACHE.npz'
        if out.exists(): raise FileExistsError(out)
        np.savez_compressed(out,gaussian_global_xyz=global_xyz,anchor=anchor,anchor_target=anchor_target,rotation=rr,scale=si['scale'],scan_130=scans[0]['points'],scan_144=scans[1]['points'],scan_160=scans[2]['points'])
        print(f'Wrote analysis-only geometry cache: {out}',flush=True)
        return
    all_points=np.concatenate([s['points'] for s in scans]); results=[]
    for label,scale,rot,trans in [*[(f'anchored_scale_{z:.4f}',z,rr,anchor_target-z*(rr@anchor)) for z in (0.55,0.65,si['scale'],0.85,1.)],('rigid_camera_fit',1.,np.array(alignment['world_rotation']),np.array(alignment['world_translation']))]:
        transformed=scale*(global_xyz@rot.T)+trans; tree=cKDTree(transformed);dists=tree.query(all_points,k=1,workers=2)[0];cursor=0;parts=[]
        for scan in scans:
            d=dists[cursor:cursor+len(scan['points'])];cursor+=len(d)
            parts.append(dict(frame=scan['frame'],points=len(d),median_m=float(np.median(d)),p90_m=float(np.quantile(d,.9)),within_0_5m=float(np.mean(d<.5)),within_1m=float(np.mean(d<1.))))
        results.append(dict(label=label,scale=scale,median_m=float(np.median(dists)),p90_m=float(np.quantile(dists,.9)),within_0_5m=float(np.mean(dists<.5)),within_1m=float(np.mean(dists<1.)),frames=parts))
    result=dict(scope='three temporally held-out scene-0071 raw LiDAR sweeps vs high-opacity Gaussian centers; exploratory camera-fitted transforms and nearby scale hypotheses; no LiDAR-based fitting; no physical surface, semantic, safety or training qualification',scene_iteration=iteration,gaussian_count=int(len(xyz)),opacity_threshold=.5,lidar_filter='forward 4-35m, lateral +/-18m, height -2.5 to 4m, range <40m in LiDAR frame',scans=[{k:v for k,v in s.items() if k!='points'} for s in scans],anchor='mean of first 120 hypothesized global camera centers',transforms=results)
    out=ROOT/'operations/hugsim_nuscenes_calibration_20261125/HELDOUT_LIDAR_GEOMETRY_DIAGNOSTIC.json';out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
