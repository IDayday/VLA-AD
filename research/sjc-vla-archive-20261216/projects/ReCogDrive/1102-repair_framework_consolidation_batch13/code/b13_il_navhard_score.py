"""Official reactive traffic and unchanged two-stage aggregation, selected IL method only."""
from b13_common import *
import argparse,concurrent.futures,multiprocessing,pickle,lzma
BASE=RUN/'navhard_transfer'
def initialize():
 environment('IL_navhard_metric/'+str(os.getpid()),'v2')
 from nv2_common import scoring,sampling
 from omegaconf import OmegaConf
 from hydra.utils import instantiate
 global SIM,SCORER,TRAFFIC,SAMPLING
 SIM,SCORER,_=scoring();SAMPLING=sampling();configuration=OmegaConf.load(V2/'navsim/planning/script/config/common/traffic_agents_policy/navsim_IDM_traffic_agents.yaml');TRAFFIC=instantiate(configuration.reactive,SAMPLING)
def score_case(case):
 import numpy as np
 from navsim.common.dataclasses import Trajectory
 from navsim.evaluate.pdm_score import pdm_score
 from nuplan.common.actor_state.state_representation import StateSE2
 from nuplan.common.geometry.convert import relative_to_absolute_poses
 folder=BASE/'scores'/case['token']
 if (folder/'COMPLETE.json').exists():return read(folder/'COMPLETE.json')
 baseline=read(IL/'scores/NAVHARD'/case['token']/'COMPLETE.json');cache=retry(lambda:pickle.load(lzma.open(baseline['cache'],'rb')));prediction=read(BASE/'predictions'/case['token']/'COMPLETE.json');assert sha(prediction['artifact']['path'])==prediction['artifact']['sha256'];plans=np.load(prediction['artifact']['path'])['trajectories'];assert plans.shape==(5,8,3) and np.isfinite(plans).all();records=[]
 for n,plan in enumerate(plans):
  result,states=pdm_score(cache,Trajectory(plan),SAMPLING,SIM,SCORER,TRAFFIC);assert np.isfinite(states).all();r=result.iloc[0].to_dict();endpoint=relative_to_absolute_poses(cache.ego_state.rear_axle,[StateSE2(*plan[-1])])[0];r.update(token=case['token'],log_name=cache.log_name,frame_type=cache.scene_type,start_time=cache.timepoint.time_s,valid=True,ego_simulated_states=states,mode='B13_IL_REPAIR',noise=n,index=case['index'],choice=prediction['choice'],endpoint_x=endpoint.x,endpoint_y=endpoint.y,start_point_x=cache.ego_state.rear_axle.x,start_point_y=cache.ego_state.rear_axle.y);records.append(r)
 folder.mkdir(parents=True,exist_ok=True);p=folder/'RAW.pkl';assert not p.exists();q=p.with_suffix('.tmp');q.write_bytes(pickle.dumps(records,protocol=pickle.HIGHEST_PROTOCOL));os.link(q,p);q.unlink();d=dict(status='COMPLETE_B13_IL_NAVHARD_RAW_SCORES',time=stamp(),token=case['token'],records=5,raw=ref(p),prediction=ref(BASE/'predictions'/case['token']/'COMPLETE.json'));atomic(folder/'COMPLETE.json',d,True);return d
def evaluate(a):
 check_code();manifest=read(NV/'resources/NAVHARD_CASES.json');rows=manifest['cases'][:2] if a.scope=='DSW' else manifest['cases'];begin=time.monotonic();count=0
 with concurrent.futures.ProcessPoolExecutor(a.workers,mp_context=multiprocessing.get_context('spawn'),initializer=initialize) as pool:
  for d in pool.map(score_case,rows,chunksize=2):count+=1;atomic(BASE/f'scores/{a.scope}/LIVE.json',dict(time=stamp(),done=count,total=len(rows),seconds=time.monotonic()-begin))
 atomic(BASE/f'scores/{a.scope}/COMPLETE.json',dict(status='COMPLETE_B13_IL_NAVHARD_METRIC_POOL',time=stamp(),scenes=count),True)
def merge():
 environment('IL_navhard_merge','v2');check_code();import numpy as np,pandas as pd
 from nv2_common import sampling
 from navsim.planning.script.run_pdm_score import create_scene_aggregators,calculate_individual_mapping_scores
 from navsim.planning.script.run_pdm_score_one_stage import compute_final_scores
 from nv2_accept import formula
 manifest=read(NV/'resources/NAVHARD_CASES.json');cases=manifest['cases'];records=[]
 for case in cases:
  d=read(BASE/'scores'/case['token']/'COMPLETE.json');assert sha(d['raw']['path'])==d['raw']['sha256'];records.extend(pickle.load(open(d['raw']['path'],'rb')))
 frame=pd.DataFrame(records);mapping={(a,b):[tuple(pair) for pair in pairs] for a,b,pairs in manifest['mapping']};assert len(mapping)==225 and len(frame)==5912*5;rows=[];group_scores=[];group_baselines=[]
 for n in range(5):
  f=frame[frame['noise']==n].copy();assert f['token'].nunique()==5912;final=compute_final_scores(create_scene_aggregators(mapping,f,sampling()));assert abs(formula(final)-final['score']).max()<1e-12;total,s1,s2=calculate_individual_mapping_scores(final[['token','weight','score']],mapping);value=float(total['score']*100);p=BASE/f'summary/IL_REPAIR_S{n}.csv';p.parent.mkdir(parents=True,exist_ok=True);assert not p.exists();final.sort_values('token').to_csv(p,index=False);base=pd.read_csv(IL/f'summary/NAVHARD/IL_BASE_S{n}.csv',float_precision='round_trip');v=[];b=[]
  for key,pairs in mapping.items():
   subset={key[0],key[1],*[token for pair in pairs for token in pair]};one={key:pairs};v.append(float(calculate_individual_mapping_scores(final.loc[final['token'].isin(subset),['token','weight','score']],one)[0]['score']*100));b.append(float(calculate_individual_mapping_scores(base.loc[base['token'].isin(subset),['token','weight','score']],one)[0]['score']*100))
  assert abs(np.mean(v)-value)<1e-9;group_scores.append(v);group_baselines.append(b);rows.append(dict(noise=n,ePDMS=value,stage_one=float(s1['score']*100),stage_two=float(s2['score']*100),CSV=ref(p)))
 observed=float(np.mean([r['ePDMS'] for r in rows]));baseline=read(IL/'summary/NAVHARD/COMPLETE.json')['mean5']['IL_BASE'];assert abs(float(np.mean(group_baselines))-baseline)<1e-9;artifact=npz(BASE/'summary/GROUP_SCORES.npz',selected=np.array(group_scores),Base=np.array(group_baselines));atomic(BASE/'ACCEPTANCE.json',dict(status='PASS_B13_IL_COMPLETE_FROZEN_METHOD_TWO_STAGE_TRANSFER',time=stamp(),groups=225,observations=5912,noises=list(range(5)),rows=rows,ePDMS=observed,IL_Base_ePDMS=baseline,delta=observed-baseline,selection=ref(RUN/'workflow/MAIN_SELECTION.json'),no_NAVHARD_training_or_selection=True,current_single_front_only=True,actual_selected_original_IL_G=True,official_reactive_traffic=True,official_two_stage_aggregation_and_formula_checked=True,group_result=artifact,same_scene_expert_fixed_all5noises=True),True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['evaluate','merge']);p.add_argument('--scope',default='formal');p.add_argument('--workers',type=int,default=80);a=p.parse_args();evaluate(a) if a.action=='evaluate' else merge()
