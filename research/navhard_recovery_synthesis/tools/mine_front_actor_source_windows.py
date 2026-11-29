"""TRAIN-only source/asset triage for front-observable interactive scenarios.

Uses existing initial-history asset inventories and unmodified original logs.
No model outcomes, policy future, simulator state or new render are used.
Output is a candidate list, not training qualification or verified visibility.
"""
import collections
import functools
import json
import math
import pickle
from pathlib import Path

import numpy as np
from c1_data_contract import train_session

ROOT=Path(__file__).resolve().parents[1]
HOLDOUT={'2021.10.11.08.31.07_veh-50','2021.10.05.07.10.04_veh-52'}
PARTS={
 '007':'worldengine_part007_history_audit_20261124T2013/history_coverage.json',
 '116':'worldengine_parts116118_history_audit_20261124T205552Z/part116_history_coverage.json',
 '118':'worldengine_parts116118_history_audit_20261124T205552Z/part118_history_coverage.json',
 '125':'worldengine_parts125128_history_audit_20261125T000920Z/part125_history_coverage.json',
 '127':'worldengine_part127_history_audit_20261124T1956/history_coverage.json',
 '128':'worldengine_parts125128_history_audit_20261125T000920Z/part128_history_coverage.json'}


@functools.lru_cache(maxsize=2)
def load_log(path):
    with open(path,'rb') as f:return pickle.load(f)


def main():
    counts=collections.Counter();sessions=collections.Counter();candidates=[];skips=[]
    for part,coverage in PARTS.items():
        entries=json.loads((ROOT/'data/worldengine/scenarios'/f'asset_local_part{part}_all/index.json').read_text());idx={x['scene_id']:x for x in entries};cover=json.loads((ROOT/'operations'/coverage).read_text());assert cover['test_data_used'] is False and cover['status']=='complete'
        for rec in sorted(cover['records'],key=lambda x:x['scene_id']):
            counts['coverage_records']+=1;row=idx[rec['scene_id']];session=row['parent_session']
            if session in HOLDOUT or not train_session(session):counts['excluded_holdout_or_nontarget_session']+=1;continue
            if row['research_split']!='train' or not row['official_navtrain_membership']:counts['not_official_train']+=1;continue
            if rec['status']!='qualified_known_coverage':counts['initial_history_not_qualified']+=1;continue
            counts['train_initial_history_qualified']+=1
            try:
                frames=load_log(row['source_log_path']);ci=row['source_current_index'];assert frames[ci]['token']==row['source_train_token']
                if ci+16>=len(frames):counts['insufficient_8s_source_horizon']+=1;continue
                current=frames[ci+8]; ann=current['anns'];asset_ids={x['token'] for x in rec['dynamic_assets'] if x.get('static_asset') is False}
                actors=[]
                for i,token in enumerate(ann['track_tokens']):
                    if str(ann['gt_names'][i])!='vehicle' or str(token) not in asset_ids:continue
                    x,y=np.asarray(ann['gt_boxes'][i,:2],dtype=float);speed=float(np.linalg.norm(ann['gt_velocity_3d'][i,:2]));dist=float(np.hypot(x,y))
                    if x>3 and dist<60 and abs(y)<x*math.tan(math.radians(35)) and speed>.5:
                        actors.append(dict(token=str(token),source_relative_xy_m=[float(x),float(y)],speed_mps=speed,distance_m=dist))
                if not actors:counts['no_front_moving_asset_in_approx_fov']+=1;continue
                path=Path('/mnt/navsim/trainval_sensor_blobs/trainval')/current['cams']['CAM_F0']['data_path'];images_available=path.is_file()
                if not images_available:counts['missing_original_current_front']+=1;continue
                candidates.append(dict(scene_id=row['scene_id'],source_train_token=row['source_train_token'],parent_session=session,asset_root=row['asset_root'],scenario=row['path'],source_log_path=row['source_log_path'],decision_source_index=ci+8,original_current_front=str(path),asset_history_receipt=str(ROOT/'operations'/coverage),initial_history_status=rec['status'],front_moving_asset_candidates=actors))
                sessions[session]+=1;counts['front_candidates']+=1
            except Exception as e:
                counts['errors']+=1;skips.append(dict(scene_id=row['scene_id'],error=repr(e)))
    out=dict(status='completed_source_triage',test_data_used=False,optimizer_updates=0,scope='Approximate original-log ego-plane FOV and initial-history asset presence only; no t4 asset validity, 3D camera projection, occlusion, actual interaction, map, signal, renderer or teacher qualification. Holdout sessions excluded. Never use as direct training data.',holdout_sessions=sorted(HOLDOUT),parts=list(PARTS),counts=dict(counts),candidate_session_counts=dict(sessions),errors=skips,candidates=candidates)
    path=ROOT/'operations/navhard_baseline_selection_20261125/WORLDENGINE_FRONT_SOURCE_TRIAGE.json';assert not path.exists();path.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(dict(counts=out['counts'],candidate_sessions=out['candidate_session_counts'],errors=len(skips))))


if __name__=='__main__':main()
