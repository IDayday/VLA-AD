"""CPU source-window gate; does not qualify rendered scenes or teachers."""
import json
import math
import pickle
from pathlib import Path

import numpy as np
from check_signal_free_map_horizon import corridor,get_maps_api,get_pacifica_parameters

ROOT=Path(__file__).resolve().parents[1]
CAMERAS=('CAM_F0','CAM_B0','CAM_L0','CAM_R0')


def main():
    triage=ROOT/'operations/navhard_baseline_selection_20261125/WORLDENGINE_FRONT_SOURCE_TRIAGE.json';data=json.loads(triage.read_text());assert data['test_data_used'] is False
    maps={};logs={};receipts={};results=[];params=get_pacifica_parameters();radius=math.hypot(max(params.front_length,params.rear_length),params.width/2)+1.
    for row in data['candidates']:
        log=row['source_log_path']
        if log not in logs:
            with open(log,'rb') as f:logs[log]=pickle.load(f)
        original=logs[log];ci=row['decision_source_index'];frames=original[ci-3:ci+9];assert len(frames)==12
        times=np.asarray([x['timestamp'] for x in frames]);maxerr=int(np.max(np.abs(times-(times[3]+np.arange(-3,9)*500000))))
        camera_paths=[dict(history=h,camera=cam,path=str(Path('/mnt/navsim/trainval_sensor_blobs/trainval')/frames[h]['cams'][cam]['data_path'])) for h in range(4) for cam in CAMERAS]
        missing=[x for x in camera_paths if not Path(x['path']).is_file()]
        receipt=row['asset_history_receipt']
        if receipt not in receipts:receipts[receipt]={x['scene_id']:x for x in json.loads(Path(receipt).read_text())['records']}
        rec=receipts[receipt][row['scene_id']];ids={x['token'] for x in rec['dynamic_assets']}
        missing_actors=[]
        for h,frame in enumerate(frames[:4]):
            ann=frame['anns']
            for i,token in enumerate(ann['track_tokens']):
                kind=str(ann['gt_names'][i]);speed=float(np.linalg.norm(ann['gt_velocity_3d'][i,:2]));distance=float(np.linalg.norm(ann['gt_boxes'][i,:2]))
                if kind in ('vehicle','pedestrian','bicycle') and speed>.5 and distance<=60 and str(token) not in ids:missing_actors.append(dict(history=h,token=str(token),kind=kind,speed_mps=speed,distance_m=distance))
        mapname=frames[3]['map_location']
        if mapname not in maps:maps[mapname]=get_maps_api('/mnt/navsim/maps','nuplan-maps-v1.0',mapname)
        xy=[f['ego2global_translation'][:2] for f in frames];control=corridor(maps[mapname],xy,radius)
        reasons=[]
        if maxerr>50000:reasons.append('source_timestamp_grid_over_50ms')
        if missing:reasons.append('missing_original_four_camera_history')
        if missing_actors:reasons.append('near_moving_source_actor_without_individual_asset')
        if not control['passed']:reasons.append('source_corridor_intersects_signal_control')
        results.append(dict(scene_id=row['scene_id'],source_train_token=row['source_train_token'],parent_session=row['parent_session'],max_timestamp_error_us=maxerr,missing_images=missing,unsupported_moving_actors=missing_actors,source_corridor=control,pre_screen_reasons=reasons,status='candidate_needs_decision_asset_and_joint_qualification' if not reasons else 'screen_rejected_for_declared_simple_protocol'))
    result=dict(status='completed_source_preflight',test_data_used=False,scope='Original source history/future and nearby annotation/asset identities plus source-route signal map. No synthetic path, active signals, asset t4 validity, actor motion response, 3D projection, occlusion, pixels, teacher or training qualification.',source_triage=str(triage),records=results)
    out=ROOT/'operations/navhard_baseline_selection_20261125/WORLDENGINE_FRONT_SOURCE_PREFLIGHT.json';assert not out.exists();out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(total=len(results),passing=sum(not x['pre_screen_reasons'] for x in results),passing_sessions=sorted({x['parent_session'] for x in results if not x['pre_screen_reasons']}))))


if __name__=='__main__':main()
