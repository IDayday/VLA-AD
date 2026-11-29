"""Find response-bearing TRAIN world rollouts for later acquisition planning.

Reads pre-existing worlds only; no acceptance, rendering or data creation.
Optimization-holdout sessions are deliberately excluded from candidate mining.
"""
import json
from pathlib import Path

import numpy as np
from c1_data_contract import train_session

ROOT=Path(__file__).resolve().parents[1]
HOLDOUT={'2021.10.11.08.31.07_veh-50','2021.10.05.07.10.04_veh-52'}


def main():
    root=ROOT/'operations';paths=[*root.glob('clean_asset_world_pool_20261125/*/*/worlds.json'),*root.glob('clean_asset_mild_offset_world_pool_20261125/*/*/worlds.json')];records=[];excluded=0
    for path in sorted(paths):
        w=json.loads(path.read_text());src=w['source_row'];session=src['parent_session']
        if session in HOLDOUT or not train_session(session):excluded+=1;continue
        assert src['research_split']=='train' and src['official_navtrain_membership'] and w['test_data_used'] is False
        if w['maximum_branch_traffic_xy_difference'][0]<=.1:continue
        a=w['branches']['route_follow']['world'];b=w['branches']['brake_2mps2_timewarp']['world'];take=w['takeover_step'];assert len(a)==len(b) and a[:take+1]==b[:take+1]
        checks=[]
        for step in (50,55,60):
            aa={x['track_token']:x for x in a[step]['actors']};bb={x['track_token']:x for x in b[step]['actors']};ego=np.asarray(b[step]['ego_rear_axle_state']);c,s=np.cos(ego[2]),np.sin(ego[2]);actors=[]
            for k in sorted(set(aa)&set(bb)):
                x,y=aa[k],bb[k]
                if x['source']!='reactive_IDM' or y['source']!='reactive_IDM':continue
                delta=np.asarray(y['center_xy_heading'][:2])-ego[:2];longitudinal=float(c*delta[0]+s*delta[1]);lateral=float(-s*delta[0]+c*delta[1]);pos_diff=float(np.linalg.norm(np.asarray(x['center_xy_heading'][:2])-np.asarray(y['center_xy_heading'][:2])));
                actors.append(dict(track_token=k,matched_editable_asset=k in src['editable_vehicle_asset_ids'],branch_position_difference_m=pos_diff,braking_ego_relative_longitudinal_m=longitudinal,braking_ego_relative_lateral_m=lateral,approx_front_center=bool(longitudinal>0 and abs(lateral)<longitudinal*np.tan(np.deg2rad(35))),caveat='simple BEV FOV, not camera projection or visibility'))
            checks.append(dict(step=step,remaining_saved_future_s=(len(a)-1-step)/10,actors=actors))
        records.append(dict(scene_id=src['scene_id'],source_train_token=src['source_train_token'],parent_session=session,requested_offset_m=w['prefix_perturbation']['desired_lateral_target_m'],worlds=str(path),maximum_branch_difference=w['maximum_branch_traffic_xy_difference'],initial_IDM_snap=w['initial_IDM_snap'],branch_checks={k:dict(metric_protocol_valid=v['checks']['metric_protocol_valid'],signal_assumption_passed=v['checks']['signal_assumption_passed'],ego_collision_count=len(v['checks']['ego_collision_instances'])) for k,v in w['branches'].items()},decision_candidates=checks))
    out=dict(status='completed_candidate_mining',scope='Existing TRAIN world state, no acceptance; branch comparison is scripted ego actions, not model action; future snapshots proposed only as future decisions, require 4s horizon extension and new render/teacher/quality/causality checks',searched_worlds=len(paths),excluded_holdout_or_nontrain=excluded,records=records)
    p=root/'navhard_baseline_selection_20261125/WORLDENGINE_INTERACTION_CANDIDATES.json';assert not p.exists();p.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(dict(searched=len(paths),excluded=excluded,response_worlds=len(records),distinct_sources=len({x['source_train_token'] for x in records}),distinct_sessions=len({x['parent_session'] for x in records}))))


if __name__=='__main__':main()
