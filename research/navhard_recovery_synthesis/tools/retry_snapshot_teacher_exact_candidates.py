"""TRAIN-only diagnostic: rank already feasible grid and reexecute targets in order."""
import argparse,json,time,traceback
from pathlib import Path
from joint_snapshot_scoring import (SAMPLING,SnapshotTrafficPolicy,build_context,evaluate_candidate,
    ego_state_to_state_array,rebase_local_poses,np,custom_safe_recovery_gate)
from pdm_grid_pilot import LATERAL,SPEED,PDMClosedPlanner,BatchIDMPolicy
from qualify_joint_traffic import checks
from worldengine_geometry import relative_poses
from pyquaternion import Quaternion
import pickle

def main():
 p=argparse.ArgumentParser()
 for n in ('worlds','checkpoint','observation','previous','output'):p.add_argument('--'+n,type=Path,required=True)
 a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);start=time.monotonic()
 report={'status':'running','test_data_used':False,'optimizer_updates':0,'accepted_for_training':False,'teacher_qualified':False,'scope':'TRAIN-only exploratory retry after best initial candidate failed exact target replay; rank previously component-feasible grid by raw progress then index, take first exact-replay pass. Not preregistered, not official EPDMS or visual/training qualification.','attempts':[]}
 try:
  prev=json.loads(a.previous.read_text());assert prev['status']=='no_teacher_passing_current_components' and prev['test_data_used'] is False
  original=prev['candidates'];ranked=sorted((r for r in original if r['passes_teacher_component_gate']),key=lambda r:(-r['metrics']['raw_route_progress_m'],r['grid_index']));assert ranked and ranked[0]['grid_index']==prev['selected_grid_index']
  world,scenario,processor,cache=build_context(a.worlds,a.checkpoint);initial=ego_state_to_state_array(world.ego)
  with Path(json.loads(a.observation.read_text())['metadata_path']).open('rb') as f:frames=pickle.load(f)
  last=frames[-1];native=[*last['ego2global_translation'][:2],Quaternion(last['ego2global_rotation']).yaw_pitch_roll[0]];physical=list(world.ego.rear_axle.serialize())
  inputs,init=processor._get_planner_inputs(scenario);planner=PDMClosedPlanner(SAMPLING,SAMPLING,BatchIDMPolicy(15.,SPEED,1.,1.5,1.5,3.),LATERAL[1:],100.);planner.initialize(init);planner.compute_planner_trajectory(inputs);states=planner._generator._state_array;assert states.shape==(35,41,11)
  poses=relative_poses(states[:,5:41:5,:3],world.ego.rear_axle)
  for original_row in ranked:
   idx=original_row['grid_index'];metrics,simulated,seq=evaluate_candidate(world,cache,poses[idx]);assert metrics==original_row['metrics'],'previous candidate does not reproduce';assert custom_safe_recovery_gate(metrics,checks(seq,scenario.map_api,world.initial,getattr(world,'traffic_controls',None)))
   physical_target=relative_poses(simulated[5:41:5,:3],world.ego.rear_axle);native_target=rebase_local_poses(physical_target,physical,native)
   exact_metrics,exact_sim,exact_world=evaluate_candidate(world,cache,physical_target);physical_checks=checks(exact_world,scenario.map_api,world.initial,getattr(world,'traffic_controls',None));passed=custom_safe_recovery_gate(exact_metrics,physical_checks)
   report['attempts'].append({'grid_index':idx,'original_progress_m':metrics['raw_route_progress_m'],'exact_passed':passed,'exact_metrics':exact_metrics,'exact_collision_count':len(physical_checks['ego_collision_instances'])})
   assert np.array_equal(initial,ego_state_to_state_array(world.ego))
   (a.output/'summary.partial.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
   if passed:
    np.savez_compressed(a.output/'teacher.npz',teacher=native_target,teacher_physical_frame=physical_target,physical_rollout=exact_sim)
    (a.output/'teacher_world.json').write_text(json.dumps(exact_world,allow_nan=False)+'\n');report.update(status='passed_exploratory_exact_replay',teacher_qualified=True,selected_grid_index=idx,teacher_path=str((a.output/'teacher.npz').resolve()));break
  else:report['status']='no_grid_candidate_passed_exact_replay'
 except Exception:report.update(status='failed',traceback=traceback.format_exc());raise
 finally:
  report['wall_seconds']=time.monotonic()-start;(a.output/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='attempts'}))
if __name__=='__main__':main()
