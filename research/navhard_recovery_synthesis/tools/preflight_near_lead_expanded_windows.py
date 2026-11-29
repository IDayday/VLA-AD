"""Decision-specific source/asset preflight for nearby same-lane candidates."""
import json
import math
import pickle
from pathlib import Path

import numpy as np
import torch
from check_signal_free_map_horizon import corridor,get_maps_api,get_pacifica_parameters

ROOT=Path(__file__).resolve().parents[1]
CAMS=('CAM_F0','CAM_B0','CAM_L0','CAM_R0')


def main():
    base=ROOT/'operations/navhard_baseline_selection_20261125';src=json.loads((base/'WORLDENGINE_NEAR_LEAD_EXPANDED_TRIAGE.json').read_text());assert not src['test_data_used'];sources={};rec_cache={};log_cache={};asset_cache={};maps={};out=[];params=get_pacifica_parameters();radius=math.hypot(max(params.front_length,params.rear_length),params.width/2)+1
    for x in src['candidates']:
        if not x['front_image_exists']:continue
        scenario=Path(x['scenario']); index=scenario.parent/'index.json'
        if str(index) not in sources:sources[str(index)]={r['scene_id']:r for r in json.loads(index.read_text())}
        row=sources[str(index)][x['scene_id']];log=row['source_log_path']
        if log not in log_cache:
            with open(log,'rb') as f:log_cache[log]=pickle.load(f)
        frames=log_cache[log];di=x['decision_source_index'];window=frames[di-3:di+9];assert len(window)==12
        times=np.asarray([f['timestamp'] for f in window],dtype='int64');err=int(np.max(np.abs(times-(times[3]+np.arange(-3,9)*500000))))
        paths=[dict(history=i,camera=cam,path=str(Path('/mnt/navsim/trainval_sensor_blobs/trainval')/f['cams'][cam]['data_path'])) for i,f in enumerate(window[:4]) for cam in CAMS];missing=[p for p in paths if not Path(p['path']).is_file()]
        receipt=x['asset_history_receipt']
        if receipt not in rec_cache:rec_cache[receipt]={v['scene_id']:v for v in json.loads(Path(receipt).read_text())['records']}
        asset_file=Path(row['asset_root'])/row['scene_id']/'background'/(row['scene_id']+'.ckpt')
        if str(asset_file) not in asset_cache:
            model=torch.load(asset_file,map_location='cpu',weights_only=False);asset_cache[str(asset_file)]={k.split('_')[-1]:v for k,v in model.items() if k not in ('background','skybox')};del model
        assets=asset_cache[str(asset_file)]; unsupported=[]
        for h,f in enumerate(window[:4]):
            anns=f['anns']
            for i,t in enumerate(anns['track_tokens']):
                kind=str(anns['gt_names'][i]);speed=float(np.linalg.norm(anns['gt_velocity_3d'][i,:2]));dist=float(np.linalg.norm(anns['gt_boxes'][i,:2]))
                if kind in ('vehicle','pedestrian','bicycle') and speed>.5 and dist<=60 and str(t) not in assets:unsupported.append(dict(history=h,token=str(t),kind=kind,speed_mps=speed,distance_m=dist))
        actor=x['track_token'];part=assets[actor];positions=np.asarray(part['state_dict']['instance_trans']).squeeze();atimes=np.asarray(part['config']['log_timestamps']).reshape(-1);assert positions.ndim==2 and len(positions)==len(atimes)
        validity=[]
        for h,f in enumerate(window[:4]):
            ii=int(np.argmin(np.abs(atimes-f['timestamp'])));validity.append(dict(history=h,source_present=actor in f['anns']['track_tokens'],asset_valid=bool(positions[ii,2]<1000),time_error_us=int(abs(atimes[ii]-f['timestamp']))))
        m=window[3]['map_location']
        if m not in maps:maps[m]=get_maps_api('/mnt/navsim/maps','nuplan-maps-v1.0',m)
        gate=corridor(maps[m],[f['ego2global_translation'][:2] for f in window],radius)
        reasons=[]
        if err>50000:reasons.append('source_timestamp_grid_over_50ms')
        if missing:reasons.append('missing_original_four_camera_history')
        if unsupported:reasons.append('near_moving_actor_without_asset')
        if any(v['source_present']!=v['asset_valid'] or v['time_error_us']>50000 for v in validity):reasons.append('target_actor_history_asset_mismatch')
        if not gate['passed']:reasons.append('source_corridor_intersects_signal_control')
        out.append(dict(initial_history_status=x['initial_history_status'],initial_history_problems=x['initial_history_problems'],scene_id=x['scene_id'],parent_session=x['parent_session'],source_train_token=x['source_train_token'],decision_offset_s=x['decision_offset_s'],track_token=actor,source_relative_xy_m=x['relative_xy_m'],max_timestamp_error_us=err,missing_images=missing,unsupported_moving_actors=unsupported,target_actor_asset_history=validity,source_corridor=gate,reasons=reasons))
    result=dict(status='completed_source_and_target_asset_preflight',test_data_used=False,scope='Original initial-history gaps remain binding until separately resolved. Decision-specific raw histories, target actor asset validity and source route signal-map checks only; no actual 3D visibility, other asset per-frame validity, synthetic intervention, dynamic safety or teacher qualification.',records=out)
    p=base/'WORLDENGINE_NEAR_LEAD_EXPANDED_PREFLIGHT.json';assert not p.exists();p.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(total=len(out),passing=sum(not x['reasons'] for x in out),reasons=[x['reasons'] for x in out])))


if __name__=='__main__':main()
