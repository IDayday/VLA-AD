"""Prepare a controlled t2.5 snapshot with explicitly released native IDM future."""
import argparse,copy,json,pickle,time,traceback
from pathlib import Path
import numpy as np
from pyquaternion import Quaternion
from joint_world import load_world_checkpoint,world_frame,ego_state_to_state_array
from qualify_joint_traffic import source,checks,PDMSimulator,S4
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'operations/navhard_baseline_selection_20261125/worldengine_62c1_controlled_lead_t2p5_snapshot_20261125/results'
LEAD='0ff1b06cf6175b56'

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--variant-dir',type=Path,required=True);p.add_argument('--branch',choices=('native','lead_smooth_brake'),required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);start=time.monotonic()
 result={'status':'running','test_data_used':False,'accepted_for_training':False,'optimizer_updates':0,'scope':'CPU physics-only controlled t2.5 state with scripted lead released to native IDM after t2.5. Invalid sensor paths; not a teacher or sample.'}
 try:
  parent=json.loads((a.variant_dir/'worlds.json').read_text());assert parent['status']=='passed_component_diagnostic' and parent['no_op_hook_exact_native_parity'] and not parent['test_data_used'];row=parent['source_row'];assert row['research_split']=='train' and row['official_navtrain_membership']
  world=load_world_checkpoint(a.variant_dir/f'takeover_{a.branch}.pkl');assert world.step==25 and 'propagate' not in world.manager.agents[LEAD].__dict__
  prefix=parent['branches'][a.branch]['world'][:26];objects,ids=world.snapshot_objects(25);assert world_frame(world.ego,objects,25,ids)==prefix[-1]
  _,scenario,_,_,_,desired=source(row);initial=ego_state_to_state_array(world.ego);targets={'route_follow':desired[25:66].copy()};brake=desired[25:66].copy();t=np.arange(41)*.1;speed=max(float(np.linalg.norm(initial[3:5])),.1);query=25+10*np.maximum(0,t-np.minimum(t,speed/2.)**2/speed);query[t>speed/2.]=25+10*speed/4.
  for col in range(11):brake[:,col]=np.interp(query,np.arange(81),np.unwrap(desired[:,col]) if col==2 else desired[:,col])
  targets['brake_2mps2_timewarp']=brake;checkpoint=pickle.dumps(world);branches={}
  for name,target in targets.items():
   branch=pickle.loads(checkpoint);target[0]=initial;physical=PDMSimulator(S4).simulate_proposals(target[None],branch.ego)[0];seq=copy.deepcopy(prefix)
   for state in physical[1:]:seq.append(branch.advance(state))
   assert len(seq)==66 and seq[:26]==prefix
   branches[name]={'world':seq,'checks':checks(seq,scenario.map_api,world.initial,world.traffic_controls)}
  with Path(row['source_log_path']).open('rb') as f:raw=pickle.load(f)
  frames=[]
  for k in (10,15,20,25):
   template=copy.deepcopy(raw[row['source_current_index']+k//5]);frame=prefix[k];ego=np.asarray(frame['ego_rear_axle_state']);template['timestamp']=frame['timestamp_us'];template['ego2global_translation']=np.array([ego[0],ego[1],template['ego2global_translation'][2]]);template['ego2global_rotation']=Quaternion(axis=[0,0,1],angle=float(ego[2])).elements
   for camera in template['cams'].values():camera['data_path']='/physics-only-not-a-policy-sensor'
   frames.append(template)
  mp=a.output/'physics_only_origin_frames.pkl';mp.write_bytes(pickle.dumps(frames));wp=a.output/'worlds.json';wp.write_text(json.dumps({'status':'component_rollout_completed','takeover_step':25,'source_row':row,'test_data_used':False,'accepted_for_training':False,'teacher_qualified':False,'traffic_control_protocol':parent['source_controls']['protocol'],'branches':branches,'scope':result['scope']},allow_nan=False)+'\n');obs=a.output/'observation.json';obs.write_text(json.dumps({'status':'physics_only_not_policy_input','metadata_path':str(mp.resolve()),'world_source':str(wp.resolve()),'test_data_used':False,'accepted_for_training':False},indent=2)+'\n')
  lead_trace=[]
  for f in branches['route_follow']['world'][25:]:
   lead=next(z for z in f['actors'] if z['track_token']==LEAD);lead_trace.append(float(np.linalg.norm(lead['velocity_xy'])))
  result.update(status='passed_physics_only_context',worlds=str(wp.resolve()),observation=str(obs.resolve()),checkpoint=str((a.variant_dir/f'takeover_{a.branch}.pkl').resolve()),takeover_step=25,lead_continuation='native_IDM_after_decision',intervention_branch=a.branch,variant_dir=str(a.variant_dir.resolve()),lead_speed_trace_mps=lead_trace,branch_collision_counts={k:len(v['checks']['ego_collision_instances']) for k,v in branches.items()})
 except Exception:result.update(status='failed',traceback=traceback.format_exc())
 result['wall_seconds']=time.monotonic()-start;(a.output/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps({k:result.get(k) for k in ('status','takeover_step','branch_collision_counts','wall_seconds','traceback')}))
 if result['status']!='passed_physics_only_context':raise SystemExit(1)
if __name__=='__main__':main()
