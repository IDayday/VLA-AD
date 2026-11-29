"""CPU-only source annotation screen; no claim of pixel completeness."""
import json
import pickle
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'operations/navhard_baseline_selection_20261125'


def main():
    triage=json.loads((BASE/'WORLDENGINE_FRONT_SOURCE_TRIAGE.json').read_text())
    strict=json.loads((BASE/'WORLDENGINE_FRONT_STRICT_ASSET_TIMELINE.json').read_text())
    indexed={r['scene_id']:r for r in triage['candidates']}
    reports={};rows=[]
    for record in strict['records']:
        row=record['source_row']; sid=row['scene_id']; candidate=indexed[sid]
        audit_path=Path(candidate['asset_history_receipt'])
        if audit_path not in reports: reports[audit_path]=json.loads(audit_path.read_text())
        audit=next(x for x in reports[audit_path]['records'] if x['scene_id']==sid)
        assets={x['token'] for x in audit['dynamic_assets']}
        with Path(row['source_log_path']).open('rb') as f:source=pickle.load(f)
        current=row['source_current_index'];assert source[current]['token']==row['source_train_token']
        frames=[];ped_tokens=set();missing_dynamic=set();missing_any=set()
        for idx in range(current-3,current+1):
            ann=source[idx]['anns'];boxes=np.asarray(ann['gt_boxes']);names=np.asarray(ann['gt_names']);vel=np.asarray(ann['gt_velocity_3d']);tokens=ann['track_tokens']
            assert len(boxes)==len(names)==len(vel)==len(tokens)
            near=np.linalg.norm(boxes[:,:2],axis=1)<=60
            humans=[];missing=[]
            for i in np.flatnonzero(near):
                kind=str(names[i]);token=str(tokens[i]);speed=float(np.linalg.norm(vel[i,:2]))
                if 'pedestrian' in kind.lower() or 'person' in kind.lower():
                    humans.append(token);ped_tokens.add(token)
                if token not in assets:
                    missing.append({'token':token,'kind':kind,'distance_m':float(np.linalg.norm(boxes[i,:2])), 'speed_mps':speed})
                    missing_any.add(token)
                    if speed >= .5:missing_dynamic.add(token)
            frames.append({'source_index':idx,'nearby_count':int(near.sum()),'human_count':len(humans),'missing_actor_ids':missing})
        rows.append({'scene_id':sid,'strict_status':record['status'],'parent_session':row['parent_session'],
            'past_4_frames':frames,'unique_humans_within_60m':len(ped_tokens),
            'unique_missing_ids_within_60m':len(missing_any),'unique_missing_moving_ids_within_60m':len(missing_dynamic),
            'editable_asset_count':len(assets),'selection_uses_model_outputs':False})
    output={'status':'source_only_actor_screen','test_data_used':False,'accepted_for_training':False,
        'scope':'4 annotated history frames, ego-plane 60m radius, present/absent asset IDs only; no occlusion, unlabeled objects, geometry, future, visual quality or training acceptance',
        'source_manifest':str((BASE/'WORLDENGINE_FRONT_STRICT_ASSET_TIMELINE.json').resolve()),'records':rows}
    path=BASE/'WORLDENGINE_FRONT_ACTOR_PRESENCE_SCREEN_20261126.json';path.write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    print(json.dumps([{'token':x['scene_id'].split('-')[-1],'status':x['strict_status'],'humans':x['unique_humans_within_60m'],'missing':x['unique_missing_ids_within_60m'],'missing_moving':x['unique_missing_moving_ids_within_60m']} for x in rows]))


if __name__=='__main__':main()
