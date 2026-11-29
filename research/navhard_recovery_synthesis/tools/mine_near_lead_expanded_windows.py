"""Pre-screen TRAIN sources for nearby same-direction lead assets over time.

Only original source annotations and initial-history asset inventories are
used; outputs are geometric candidates, not visibility or data qualification.
"""
import collections
import json
import math
from pathlib import Path

import numpy as np
from mine_front_actor_source_windows import ROOT,HOLDOUT,PARTS,load_log,train_session


def main():
    counts=collections.Counter();rows=[]
    for part,coverage in PARTS.items():
        source=json.loads((ROOT/'data/worldengine/scenarios'/f'asset_local_part{part}_all/index.json').read_text());idx={r['scene_id']:r for r in source};cov=json.loads((ROOT/'operations'/coverage).read_text());assert cov['test_data_used'] is False
        for rec in sorted(cov['records'],key=lambda x:x['scene_id']):
            row=idx[rec['scene_id']];session=row['parent_session'];counts['sources']+=1
            if session in HOLDOUT or not train_session(session):counts['excluded_session']+=1;continue
            if row['research_split']!='train' or not row['official_navtrain_membership']:counts['not_initially_qualified']+=1;continue
            frames=load_log(row['source_log_path']);ci=row['source_current_index'];assert frames[ci]['token']==row['source_train_token'];assets={x['token'] for x in rec['dynamic_assets'] if x.get('static_asset') is False}
            for k in [2,3,4,5,6,7,8]:
                if ci+k+8>=len(frames):counts['insufficient_future']+=1;continue
                f=frames[ci+k];ann=f['anns'];counts['source_time_windows']+=1
                for i,t in enumerate(ann['track_tokens']):
                    if str(t) not in assets or str(ann['gt_names'][i])!='vehicle':continue
                    x,y=map(float,ann['gt_boxes'][i,:2]);yaw=float((ann['gt_boxes'][i,6]+np.pi)%(2*np.pi)-np.pi);v=float(np.linalg.norm(ann['gt_velocity_3d'][i,:2]));
                    if 6<x<35 and abs(y)<2.25 and abs(yaw)<math.pi/4 and v>.5:
                        image=Path('/mnt/navsim/trainval_sensor_blobs/trainval')/f['cams']['CAM_F0']['data_path'];rows.append(dict(scene_id=row['scene_id'],source_train_token=row['source_train_token'],parent_session=session,source_log_path=row['source_log_path'],decision_source_index=ci+k,decision_offset_s=k*.5,track_token=str(t),relative_xy_m=[x,y],relative_heading_rad=yaw,actor_speed_mps=v,front_image_exists=image.is_file(),asset_history_receipt=str(ROOT/'operations'/coverage),initial_history_status=rec['status'],initial_history_problems=rec.get('problems',[]),scenario=row['path'],asset_root=row['asset_root']))
    out=dict(status='completed_source_only_triage',test_data_used=False,optimizer_updates=0,scope='Original logged annotations, approximate same-lane and same-direction geometry; initial-history asset inventory including previously rejected source histories, which remain unqualified until independently audited. No current asset validity, actual 3D projection, occlusion, reaction, safety, teacher or rendering qualification; all holdouts excluded.',counts=dict(counts),candidates=rows)
    p=ROOT/'operations/navhard_baseline_selection_20261125/WORLDENGINE_NEAR_LEAD_EXPANDED_TRIAGE.json';assert not p.exists();p.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(dict(counts=out['counts'],candidates=len(rows),sources=len({x['source_train_token'] for x in rows}),sessions=len({x['parent_session'] for x in rows}),images_available=sum(x['front_image_exists'] for x in rows))))


if __name__=='__main__':main()
