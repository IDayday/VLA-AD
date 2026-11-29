"""Check whether exploratory LiDAR registration preserves camera alignment."""
import json
import numpy as np
from scipy.spatial.transform import Rotation
from audit_hugsim_nuscenes_calibration import ROOT,NUSC,rows,pose


def main():
    op=ROOT/'operations/hugsim_nuscenes_calibration_20261125'; a=json.loads((op/'RIGID_TIME_ALIGNMENT_AUDIT_v2.json').read_text());reg=json.loads((op/'LIDAR_REGISTRATION_EXPLORATORY.json').read_text()); z=np.load(op/'LIDAR_GEOMETRY_ANALYSIS_CACHE.npz');scene=next(x for x in json.loads((NUSC/'scene.json').read_text()) if x['name']=='scene-0071')
    samples={x['token']:x for x in json.loads((NUSC/'sample.json').read_text()) if x['scene_token']==scene['token']};sensors={x['token']:x for x in json.loads((NUSC/'sensor.json').read_text())};cal={x['token']:x for x in json.loads((NUSC/'calibrated_sensor.json').read_text())}
    sd=[x for x in rows(NUSC/'sample_data.json') if x['sample_token'] in samples and sensors[cal[x['calibrated_sensor_token']]['sensor_token']]['channel']=='CAM_FRONT'];sd.sort(key=lambda x:x['timestamp']);need={x['ego_pose_token'] for x in sd};ego={x['token']:x for x in rows(NUSC/'ego_pose.json') if x['token'] in need}
    source=np.stack([pose(ego[x['ego_pose_token']]['rotation'],ego[x['ego_pose_token']]['translation'])@pose(cal[x['calibrated_sensor_token']]['rotation'],cal[x['calibrated_sensor_token']]['translation']) for x in sd]); st=np.array([(x['timestamp']-a['first_source_timestamp'])/1e6 for x in sd]);meta=json.loads((ROOT/'data/hugsim/native_scene0071/scene-0071/meta_data.json').read_text());frames=[f for f in meta['frames'] if '/CAM_FRONT/' in f['rgb_path']];w=np.linalg.inv(np.asarray(meta['inv_pose']));x=np.stack([w@np.asarray(f['camtoworld']) for f in frames]);time=np.array([f['timestamp']+a['exploratory_similarity_fit']['offset_s'] for f in frames]);idx=np.abs(st[:,None]-time[None,:]).argmin(0);ref=source[idx];anchor=z['anchor']
    result={}
    for label,r,s,t in [('camera_fit',z['rotation'],float(z['scale']),z['anchor_target']),('lidar_fitted',np.asarray(reg['rotation']),reg['scale'],np.asarray(reg['anchor_target']))]:
        pred=s*((x[:,:3,3]-anchor)@r.T)+t;err=np.linalg.norm(pred-ref[:,:3,3],axis=1);rot=np.einsum('ij,njk->nik',r,x[:,:3,:3]);angle=Rotation.from_matrix(np.einsum('nji,njk->nik',rot,ref[:,:3,:3])).magnitude()*180/np.pi
        result[label]={name:dict(position_mean_m=float(np.mean(err[selection])),position_max_m=float(np.max(err[selection])),rotation_mean_deg=float(np.mean(angle[selection])),rotation_max_deg=float(np.max(angle[selection]))) for name,selection in [('camera_fit_0_119',slice(0,120)),('camera_holdout_120_179',slice(120,180))]}
    out=dict(scope='camera-pose regression check at camera-derived temporal correspondence; camera holdout overlaps LiDAR registration frames so not an independent test of that fit',results=result);(op/'LIDAR_REGISTRATION_CAMERA_TRADEOFF.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))


if __name__=='__main__':main()
