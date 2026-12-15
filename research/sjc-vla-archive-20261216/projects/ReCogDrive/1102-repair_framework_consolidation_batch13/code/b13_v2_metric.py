"""Separate v2 process; exact incoming/outgoing EC with fixed original-IL neighbours."""
from b13_common import *
import pickle,lzma,functools
def initialize():
 environment('v2_metric/'+str(os.getpid()),'v2');import navsim
 assert Path(navsim.__file__).resolve().is_relative_to(V2)
 from nv2_common import scoring,sampling
 global SIM,SCORER,TRAFFIC,SAMPLING
 SIM,SCORER,TRAFFIC=scoring();SAMPLING=sampling()
@functools.lru_cache(maxsize=8)
def raw(pop,token,folder=None):
 d=read((Path(folder) if folder else IL/'scores')/pop/token/'COMPLETE.json');return retry(lambda:pickle.load(open(d['raw']['path'],'rb')))
def ec(now,past):
 import numpy as np
 from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_comfort_metrics import ego_is_two_frame_extended_comfort
 gap=now['start_time']-past['start_time'];assert 0<gap<.55,gap;overlap=round(gap/.1)
 a=now['ego_simulated_states'][:-overlap][None];b=past['ego_simulated_states'][overlap:][None]
 return float(ego_is_two_frame_extended_comfort(a,b,np.arange(a.shape[1])*.1)[0])
def final(record,extended):
 import pandas as pd
 from navsim.planning.script.run_pdm_score_one_stage import compute_final_scores
 d=dict(record,two_frame_extended_comfort=extended);d.pop('ego_simulated_states',None)
 return float(compute_final_scores(pd.DataFrame([d])).iloc[0]['score']*100)
def score(job):
 import numpy as np
 from navsim.common.dataclasses import Trajectory
 from navsim.evaluate.pdm_score import pdm_score
 row=job['case'];pop=row['population'];token=row['token'];cachefile=row['cache'];cache=retry(lambda:pickle.load(lzma.open(cachefile,'rb')))
 folder=job.get('baseline_root',row.get('baseline_root'));baseline=raw(pop,token,folder);out=[]
 for spec in job['records']:
  n=spec.get('noise',0);base=baseline[n];previous=raw(pop,row['previous'],folder)[n] if row.get('previous') else None;following=raw(pop,row['following'],folder)[n] if row.get('following') else None
  value,states=pdm_score(cache,Trajectory(np.asarray(spec['trajectory'],dtype=np.float32)),SAMPLING,SIM,SCORER,TRAFFIC)
  assert np.isfinite(states).all();r=value.iloc[0].to_dict();r.update(token=token,log_name=cache.log_name,frame_type=cache.scene_type,start_time=cache.timepoint.time_s,valid=True,ego_simulated_states=states)
  own=final(r,ec(r,previous) if previous else float('nan'));base_own=final(base,ec(base,previous) if previous else float('nan'))
  next_change=0.
  if following:next_change=final(following,ec(following,r))-final(following,ec(following,base))
  entry=dict(arm=spec['arm'],noise=n,conditional_ePDMS=own,baseline_ePDMS=base_own,outgoing_EC_score_change=next_change,population_marginal_scaled=own-base_own+next_change,selection_objective=own+next_change,components={k:float(r[k]) for k in ['no_at_fault_collisions','drivable_area_compliance','driving_direction_compliance','traffic_light_compliance','time_to_collision_within_bound','ego_progress','lane_keeping','history_comfort']})
  if job.get('include_policy'):entry['policy']=policy_record(r)
  out.append(entry)
 return out

def policy_record(record):
 import numpy as np
 fields=['no_at_fault_collisions','drivable_area_compliance','time_to_collision_within_bound','ego_progress','driving_direction_compliance','history_comfort']
 states=np.array(record['ego_simulated_states'],copy=True);assert states.dtype==np.float64 and np.isfinite(states).all();frame=record['frame_type'];frame=frame.value if hasattr(frame,'value') else str(frame)
 return dict(states=states,weighted_metrics=np.array(record['weighted_metrics'],np.float64,copy=True),weighted_weights=np.array(record['weighted_metrics_array'],np.float64,copy=True),multiplicative=float(record['multiplicative_metrics_prod']),terms=np.array([final(record,0.),final(record,1.),final(record,float('nan'))],np.float64),components=np.array([float(record[k]) for k in fields],np.float64),start_time=float(record['start_time']),log_name=str(record['log_name']),frame_type=frame)

def score_bundle(job):
 row=job['case'];result=score(dict(job,include_policy=True));baseline=raw(row['population'],row['token']);previous=raw(row['population'],row['previous']) if row.get('previous') else None;base=[]
 for n,r in enumerate(baseline):
  value=policy_record(r);value['conditional_ePDMS']=final(r,ec(r,previous[n]) if previous else float('nan'));base.append(value)
 return dict(records=result,Base=base)
