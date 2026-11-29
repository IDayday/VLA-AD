"""CPU finite PDM-control-grid feasibility proxy, independent of learned proposals."""
import argparse
import concurrent.futures as cf
import json
import pickle
from pathlib import Path
import time
import traceback
import numpy as np
from qualify_geometry import ROOT, SAMPLING, Scene, SensorConfig, NavSimScenario, MetricCacheProcessor
from score_recovery import score_pool
from label_fpd_cache import SAFETY, atomic_json
from navsim.planning.simulation.planner.pdm_planner.pdm_closed_planner import PDMClosedPlanner
from navsim.planning.simulation.planner.pdm_planner.proposal.batch_idm_policy import BatchIDMPolicy

LATERAL=[0.,-1.5,-1.,-.5,.5,1.,1.5]
SPEED=[.2,.4,.6,.8,1.]
GRID=[{'lateral_offset_m':lat,'speed_limit_fraction':speed} for lat in LATERAL for speed in SPEED]
COARSE=[i for i,g in enumerate(GRID) if g['lateral_offset_m'] in [-1.,0.,1.] and g['speed_limit_fraction'] in [.2,.6,1.]]

def one(job):
 row,record,output=job;start=time.monotonic();key=row['scene_id'];output=Path(output)
 try:
  assert record['scene_id']==key and record['source_kind']=='recovery'
  cache=pickle.load(open(record['context_path'],'rb'))
  frames=pickle.load(open(row['metadata_path'],'rb'))
  frames=[dict(f,lidar_path=f.get('lidar_path') or '') for f in frames]
  scene=Scene.from_scene_dict_list(frames,Path('/unused'),4,8,SensorConfig.build_no_sensors())
  scenario=NavSimScenario(scene,'/mnt/navsim/maps','nuplan-maps-v1.0')
  assert np.allclose(np.array(scenario.initial_ego_state.rear_axle.serialize()),np.array(cache.ego_state.rear_axle.serialize()),atol=1e-8)
  processor=MetricCacheProcessor(None,False,SAMPLING)
  inputs,initialization=processor._get_planner_inputs(scenario)
  planner=PDMClosedPlanner(SAMPLING,SAMPLING,
     BatchIDMPolicy(15.,SPEED,1.,1.5,1.5,3.),LATERAL[1:],100.)
  planner.initialize(initialization);planner.compute_planner_trajectory(inputs)
  states=planner._generator._state_array
  assert states.shape==(35,41,11) and np.isfinite(states).all()
  manager=planner._proposal_manager
  assert len(manager)==35
  for i in range(35):assert manager[i].lateral_idx==i//5 and manager[i].longitudinal_idx==i%5
  absolute=states[:,5:41:5,:3].copy();origin=cache.ego_state.rear_axle
  delta=absolute[...,:2]-np.array([origin.x,origin.y]);c,s=np.cos(origin.heading),np.sin(origin.heading)
  relative=absolute.copy();relative[...,0]=delta[...,0]*c+delta[...,1]*s
  relative[...,1]=-delta[...,0]*s+delta[...,1]*c
  relative[...,2]=(absolute[...,2]-origin.heading+np.pi)%(2*np.pi)-np.pi
  metrics=score_pool(cache,relative)
  feasible=np.array([all(m[h]>=1-1e-8 for h in SAFETY) and m['ego_progress']>=.5 for m in metrics])
  # Overlap disqualifies apparent recoverability even when native replay filters it.
  overlap=record['initial_overlap_track_tokens']
  if overlap:feasible[:]=False
  path=output/(key+'.npz');tmp=path.with_name(path.name+'.tmp')
  with tmp.open('wb') as f:np.savez_compressed(f,trajectories=relative,feasible=feasible,coarse_indices=np.array(COARSE))
  tmp.rename(path)
  result={'status':'passed','scene_id':key,'parent_session':row['parent_session'],'research_split':row['research_split'],
          'grid_path':str(path),'metrics':metrics,'fine_feasible_fraction':float(feasible.mean()),
          'coarse_feasible_fraction':float(feasible[COARSE].mean()),'initial_overlap_track_tokens':overlap,
          'grid_size':35,'coarse_grid_size':9,'learner_proposals_used':False,
          'offset_longitudinal_m':row['current_offset_longitudinal_m'],
          'offset_lateral_m':row['current_offset_lateral_m'],'offset_heading_rad':row['current_offset_heading_rad'],
          'ego_velocity_acceleration':row['current_velocity_acceleration'],'driving_command':row['driving_command'],
          'map_name':row['map_name'],'context_path':record['context_path'],'seconds':time.monotonic()-start}
 except Exception:
  result={'status':'failed','scene_id':key,'traceback':traceback.format_exc(),'seconds':time.monotonic()-start}
 atomic_json(output/(key+'.json'),result);return result

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
 p.add_argument('--workers',type=int,default=8);p.add_argument('--smoke',action='store_true');args=p.parse_args()
 assert 1<=args.workers<=16
 args.output.mkdir(parents=True,exist_ok=False);start=time.monotonic()
 cohort=json.loads((ROOT/'data/manifests/pilot_paired_cohort_v1.json').read_text())
 labels=json.loads((ROOT/'operations/label_full_20261124T1830/results/summary.json').read_text())
 assert labels['status']=='passed' and labels['complete_cohort'] and len(labels['records'])==978
 qualified=set(labels['qualified_train_pair_ids']);assert len(qualified)==348
 rows=[r for r in cohort['rows'] if r['research_split']=='dev' or r['scene_id'] in qualified]
 assert len(rows)==438 and sum(r['research_split']=='dev' for r in rows)==90
 if args.smoke:rows=rows[:3]
 records={r['scene_id']:r for r in labels['records'] if r['source_kind']=='recovery'}
 jobs=[(r,records[r['scene_id']],str(args.output)) for r in rows]
 with cf.ProcessPoolExecutor(max_workers=args.workers) as pool:
  results=[]
  for result in pool.map(one,jobs):
   results.append(result)
   if len(results)<=3 or len(results)%25==0:print(json.dumps({'completed':len(results),'total':len(rows),'last_status':result['status']}),flush=True)
 failures=[r for r in results if r['status']!='passed']
 report={'status':'passed' if not failures else 'failed','coverage_scope':'smoke' if args.smoke else 'full438',
         'records':results,'failures':failures,'grid':GRID,'coarse_indices':COARSE,
         'scope':'Finite independent PDM policy grid; replay safety+progress>=.5; not exhaustive recoverability',
         'test_data_used':False,'gpu_hours':0,'wall_seconds':time.monotonic()-start}
 atomic_json(args.output/'summary.json',report)
 assert not failures,[(r['scene_id'],r['traceback']) for r in failures]

if __name__=='__main__':main()
