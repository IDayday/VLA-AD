"""Controlled front-actor braking on a preserved TRAIN world, CPU only.

Engineering probe: same logged-source ego rollout in both branches, one
native-IDM actor follows its existing route but receives a smooth prescribed
speed profile. The future is NOT a recovery teacher or model input. No model,
pixels, training data or score is generated here.
"""
import argparse
import copy
import json
import pickle
import time
import traceback
from pathlib import Path

import numpy as np
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from joint_world import load_world_checkpoint,world_frame,ego_state_to_state_array
from qualify_joint_traffic import source,checks,PDMSimulator
from source_traffic_lights import canonical_source_control_schedule

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'operations/navhard_baseline_selection_20261125/worldengine_front_interaction_probe_20261125'
TOKEN='5a7637c707425411'
LEAD='c80e0d75e40955f6'


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    result=dict(status='running',test_data_used=False,optimizer_updates=0,accepted_for_training=False,scope='one TRAIN world, fixed source ego trajectory, native traffic plus bounded scripted lead; not a VLA loop, teacher, rendered sample or physical-safety certification')
    try:
        manifest=json.loads((BASE/'source_manifest.json').read_text());row=next(x for x in manifest['rows'] if x['source_train_token']==TOKEN);assert row['research_split']=='train' and row['official_navtrain_membership'] and LEAD in row['editable_vehicle_asset_ids']
        parent_path=BASE/'zero'/row['scene_id'];parent=json.loads((parent_path/'worlds.json').read_text());world=load_world_checkpoint(parent_path/'takeover_world.pkl');assert world.step==40 and LEAD in world.manager.agents
        before_logged=pickle.dumps(world.logged);before_manager=pickle.dumps(world.manager);old_len=len(world.logged);old_times=[x.time_us for x in world.times]
        _,scenario,_,times,logged,desired=source(row,horizon_seconds=10);assert [x.time_us for x in times[:old_len]]==old_times;world.logged.extend(logged[old_len:]);world.times.extend(times[old_len:]);assert pickle.dumps(world.logged[:old_len])==before_logged and pickle.dumps(world.manager)==before_manager
        controls,control_summary=canonical_source_control_schedule(scenario,100);assert world.traffic_controls==controls[:old_len];world.traffic_controls.extend(controls[old_len:]);assert len(world.logged)==len(world.times)==len(world.traffic_controls)==101
        initial=ego_state_to_state_array(world.ego);target=desired[40:91].copy();target[0]=initial;sampling=TrajectorySampling(num_poses=50,interval_length=.1);ego=PDMSimulator(sampling).simulate_proposals(target[None],world.ego)[0];assert ego.shape==(51,11) and np.isfinite(ego).all()
        prior=parent['branches']['route_follow']['world'][:41];objects,ids=world.snapshot_objects(40);assert world_frame(world.ego,objects,40,ids)==prior[-1]
        base_checkpoint=pickle.dumps(world);branches={};velocity_traces={}
        for mode in ('native','lead_smooth_brake'):
            branch=pickle.loads(base_checkpoint);seq=copy.deepcopy(prior);lead=branch.manager.agents[LEAD];v0=float(lead.velocity);assert v0>1.;speeds=[v0];progress=[]
            for n in range(1,51):
                actor=branch.manager.agents[LEAD];path_before=actor._path;prior_progress=float(actor.progress);prior_velocity=float(actor.velocity)
                frame=branch.advance(ego[n]);actor=branch.manager.agents[LEAD]
                if mode=='lead_smooth_brake':
                    assert actor._path is path_before, 'IDM replanned route; refuse to adjust private progress across a path change'
                    u=n/50.;speed=v0*(1.-3*u*u+2*u*u*u);new_progress=prior_progress+.05*(prior_velocity+speed)
                    assert actor._path.get_start_progress()<=new_progress<=actor._path.get_end_progress()
                    actor._state.progress=new_progress;actor._state.velocity=speed
                    objects,ids=branch.snapshot_objects(branch.step);assert LEAD in ids;frame=world_frame(branch.ego,objects,branch.step,ids)
                seq.append(frame);speeds.append(float(actor.velocity));progress.append(float(actor.progress))
            assert len(seq)==91 and seq[:41]==prior
            branches[mode]=dict(world=seq,checks=checks(seq,scenario.map_api,branch.initial,branch.traffic_controls));velocity_traces[mode]=dict(speeds_mps=speeds,progress_m=progress)
        differences=[]
        for i in range(41,91):
            x={z['track_token']:z for z in branches['native']['world'][i]['actors']};y={z['track_token']:z for z in branches['lead_smooth_brake']['world'][i]['actors']};assert LEAD in x and LEAD in y
            differences.append(dict(step=i,lead_xy_difference_m=float(np.linalg.norm(np.asarray(x[LEAD]['center_xy_heading'][:2])-np.asarray(y[LEAD]['center_xy_heading'][:2]))),ego_state_equal=branches['native']['world'][i]['ego_rear_axle_state']==branches['lead_smooth_brake']['world'][i]['ego_rear_axle_state']))
        v=np.asarray(velocity_traces['lead_smooth_brake']['speeds_mps']);acc=np.diff(v)/.1;jerk=np.diff(acc)/.1
        assert np.min(v)>=0 and np.max(np.abs(acc))<=2.0 and np.max(np.abs(jerk))<=2.0 and all(x['ego_state_equal'] for x in differences)
        result.update(status='passed_component_diagnostic',scene_id=row['scene_id'],source_session=row['parent_session'],source_train_token=TOKEN,lead_token=LEAD,shared_history_steps=41,decision_step=50,decision_history_steps=[35,40,45,50],future_support_through_step=90,lead_intervention='progress integrated along native IDM path with five-second smoothstep speed deceleration, starting after step40',other_actor_manager='native IDM propagation, excluding intervention override; logged actors explicitly replayed',source_controls=control_summary,initial_lead_speed_mps=v0,max_abs_accel_mps2=float(np.max(np.abs(acc))),max_abs_jerk_mps3=float(np.max(np.abs(jerk))),actor_differences=differences,velocity_traces=velocity_traces,branch_checks={k:v['checks'] for k,v in branches.items()},causal_scope='At decision step50 use only states and rendered images through step50; future actor controls/states are privileged simulation state; no policy consumes them here.')
        (a.output/'worlds.json').write_text(json.dumps(dict(result,branches=branches),allow_nan=False)+'\n')
    except Exception:result.update(status='failed',traceback=traceback.format_exc())
    result['wall_seconds']=time.monotonic()-start;(a.output/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps({k:result.get(k) for k in ('status','scene_id','max_abs_accel_mps2','max_abs_jerk_mps3','wall_seconds','traceback')}),flush=True)
    if result['status']!='passed_component_diagnostic':raise SystemExit(1)


if __name__=='__main__':main()
