"""Exploratory held-out rigid/time alignment of one public reconstruction.

Training points fit an offset and SE(3); final third is held out temporally.
It is diagnostic only, with no export as a calibrated sensor transform.
"""
import json
import numpy as np
from scipy.spatial.transform import Rotation
from audit_hugsim_nuscenes_calibration import ROOT, NUSC, rows, pose


def rigid_fit(a, b):
    a0=a.mean(0); b0=b.mean(0); u,_,vt=np.linalg.svd((a-a0).T@(b-b0)); rr=vt.T@u.T
    if np.linalg.det(rr)<0:
        vt[-1]*=-1; rr=vt.T@u.T
    return rr,b0-rr@a0


def similarity_fit(a, b):
    a0=a.mean(0); b0=b.mean(0); rr,_=rigid_fit(a,b)
    rotated=(a-a0)@rr.T
    scale=float(np.sum(rotated*(b-b0))/np.sum((a-a0)**2))
    return rr,b0-scale*rr@a0,scale


def main():
    scene=next(x for x in json.loads((NUSC/'scene.json').read_text()) if x['name']=='scene-0071')
    samples={x['token']:x for x in json.loads((NUSC/'sample.json').read_text()) if x['scene_token']==scene['token']}
    sensors={x['token']:x for x in json.loads((NUSC/'sensor.json').read_text())}; calibrations={x['token']:x for x in json.loads((NUSC/'calibrated_sensor.json').read_text())}
    source=[x for x in rows(NUSC/'sample_data.json') if x['sample_token'] in samples and sensors[calibrations[x['calibrated_sensor_token']]['sensor_token']]['channel']=='CAM_FRONT']; source.sort(key=lambda x:x['timestamp'])
    need={x['ego_pose_token'] for x in source}; ego={x['token']:x for x in rows(NUSC/'ego_pose.json') if x['token'] in need}
    source_m=[]
    for x in source:
        e=ego[x['ego_pose_token']]; c=calibrations[x['calibrated_sensor_token']]; source_m.append(pose(e['rotation'],e['translation'])@pose(c['rotation'],c['translation']))
    source_m=np.stack(source_m); t0=source[0]['timestamp']; source_t=np.array([(x['timestamp']-t0)/1e6 for x in source])
    meta=json.loads((ROOT/'data/hugsim/native_scene0071/scene-0071/meta_data.json').read_text()); global_local=np.linalg.inv(np.asarray(meta['inv_pose'])); frames=[x for x in meta['frames'] if '/CAM_FRONT/' in x['rgb_path']]; obs=np.stack([global_local@np.asarray(x['camtoworld']) for x in frames]); times=np.array([x['timestamp'] for x in frames]); n=len(times); split=n*2//3
    candidates=[]; similarity_candidates=[]
    # Deterministic grid over possible start times, chosen on first 2/3 only.
    for offset in np.arange(0,max(0.,source_t[-1]-times[-1])+0.001,0.025):
        ids=np.searchsorted(source_t,times+offset).clip(1,len(source_t)-1); prev=ids-1; ids=np.where(abs(source_t[prev]-(times+offset))<abs(source_t[ids]-(times+offset)),prev,ids)
        gaps=abs(source_t[ids]-(times+offset))
        if max(gaps)>0.06: continue
        ref=source_m[ids]; rr,tt=rigid_fit(obs[:split,:3,3],ref[:split,:3,3]); fit=(obs[:,:3,3]@rr.T)+tt; errs=np.linalg.norm(fit-ref[:,:3,3],axis=1)
        candidates.append((float(np.mean(errs[:split])),float(offset),ids,rr,tt,errs,gaps))
        sr,st,scale=similarity_fit(obs[:split,:3,3],ref[:split,:3,3]); serr=np.linalg.norm(scale*(obs[:,:3,3]@sr.T)+st-ref[:,:3,3],axis=1)
        similarity_candidates.append((float(np.mean(serr[:split])),float(offset),ids,sr,st,scale,serr,gaps))
    if not candidates: raise RuntimeError('no time alignment covers all frames')
    _,offset,ids,rr,tt,errs,gaps=min(candidates,key=lambda x:x[0]); ref=source_m[ids]; aligned=np.einsum('ij,njk->nik',rr,obs[:,:3,:3]); rot=Rotation.from_matrix(np.einsum('nji,njk->nik',aligned,ref[:,:3,:3])).magnitude()*180/np.pi
    result=dict(scope='exploratory 3D rigid fit and time grid, best training position fit, final third held out; no correspondence or calibration certification',source_scene='scene-0071',frames=n,fit_frames=split,heldout_frames=n-split,first_source_timestamp=t0,offset_s=offset,max_timestamp_gap_s=float(max(gaps)),fit_mean_position_error_m=float(np.mean(errs[:split])),heldout_mean_position_error_m=float(np.mean(errs[split:])),heldout_max_position_error_m=float(max(errs[split:])),fit_mean_rotation_error_deg=float(np.mean(rot[:split])),heldout_mean_rotation_error_deg=float(np.mean(rot[split:])),world_rotation=rr.tolist(),world_translation=tt.tolist(),num_grid_candidates=len(candidates))
    _,soffset,sids,sr,st,scale,serr,sgaps=min(similarity_candidates,key=lambda x:x[0]);saligned=np.einsum('ij,njk->nik',sr,obs[:,:3,:3]);srot=Rotation.from_matrix(np.einsum('nji,njk->nik',saligned,source_m[sids,:3,:3])).magnitude()*180/np.pi
    result['exploratory_similarity_fit']=dict(offset_s=soffset,scale=scale,fit_mean_position_error_m=float(np.mean(serr[:split])),heldout_mean_position_error_m=float(np.mean(serr[split:])),heldout_max_position_error_m=float(max(serr[split:])),fit_mean_rotation_error_deg=float(np.mean(srot[:split])),heldout_mean_rotation_error_deg=float(np.mean(srot[split:])),max_timestamp_gap_s=float(max(sgaps)),world_rotation=sr.tolist(),world_translation=st.tolist(),warning='fit selected on position only; scale is hypothesis, not calibration')
    p=ROOT/'operations/hugsim_nuscenes_calibration_20261125/RIGID_TIME_ALIGNMENT_AUDIT_v2.json';p.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
