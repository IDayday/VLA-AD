"""Original IL actual plans through unchanged official v2 evaluation."""
from nv2_il_common import *
import argparse,pickle,lzma,concurrent.futures,multiprocessing,functools,traceback

def initialize(pop):
 setup('IL_metric/'+pop+'/'+str(os.getpid()))
 global POP,SIM,SCORER,TRAFFIC
 POP=pop;SIM,SCORER,TRAFFIC=scoring()
 if pop=='NAVHARD':
  from omegaconf import OmegaConf
  from hydra.utils import instantiate
  cfg=OmegaConf.load(V2/'navsim/planning/script/config/common/traffic_agents_policy/navsim_IDM_traffic_agents.yaml');TRAFFIC=instantiate(cfg.reactive,sampling())

def score_case(case):
 import numpy as np
 from navsim.common.dataclasses import Trajectory
 from navsim.evaluate.pdm_score import pdm_score
 from nuplan.common.actor_state.state_representation import StateSE2
 from nuplan.common.geometry.convert import relative_to_absolute_poses
 out=IL/'scores'/POP/case['token'];done=out/'COMPLETE.json'
 if done.exists():return read(done)
 if POP=='NAVHARD':
  matches=list((ROOT/'metric_cache_navhard_v2'/case['log_name']).glob('*/'+case['token']+'/metric_cache.pkl'));assert len(matches)==1,(case['token'],matches);cachefile=matches[0]
 else:cachefile=Path(read(ROOT/f'results/{POP}/case{case["global_index"]:06d}/COMPLETE.json')['cache'])
 cache=retry(lambda:pickle.load(lzma.open(cachefile,'rb')));assert cache.token==case['token'] if hasattr(cache,'token') else True
 receipt=prediction_path(POP,case)/'COMPLETE.json';sources=[]
 if receipt.exists():
  prediction=read(receipt);assert sha(prediction['artifact']['path'])==prediction['artifact']['sha256'];plans=np.load(prediction['artifact']['path'])['trajectories'];sources.append(ref(receipt))
 else:
  assert POP=='TEST';rr=[old_record(case,n,POP) for n in range(5)];plans=np.array([r[0]['trajectory'] for r in rr],np.float32);sources=[ref(r[1]) for r in rr]
 assert plans.shape==(5,8,3) and np.isfinite(plans).all();records=[]
 for noise,plan in enumerate(plans):
  value,states=pdm_score(cache,Trajectory(plan),sampling(),SIM,SCORER,TRAFFIC);row=value.iloc[0].to_dict();assert np.isfinite(states).all() and np.isfinite(value['pdm_score']).all();row.update(token=case['token'],log_name=cache.log_name,frame_type=cache.scene_type,start_time=cache.timepoint.time_s,valid=True,ego_simulated_states=states,mode='IL_BASE',noise=noise,index=case.get('global_index',case.get('index')),choice=0)
  if POP=='NAVHARD':
   endpoint=relative_to_absolute_poses(cache.ego_state.rear_axle,[StateSE2(*plan[-1])])[0];row.update(endpoint_x=endpoint.x,endpoint_y=endpoint.y,start_point_x=cache.ego_state.rear_axle.x,start_point_y=cache.ego_state.rear_axle.y)
  records.append(row)
 out.mkdir(parents=True,exist_ok=True);target=out/'RAW.pkl';tmp=target.with_suffix('.tmp');tmp.write_bytes(pickle.dumps(records,protocol=pickle.HIGHEST_PROTOCOL));os.replace(tmp,target)
 d=dict(status='COMPLETE_NV2_ORIGINAL_IL_SCENE_SCORES',time=stamp(),population=POP,token=case['token'],records=5,raw=ref(target),cache=str(cachefile),trajectory_sources=sources);atomic(done,d,True);return d

def worker(a):
 setup('IL_metric_pool/'+a.population+'/'+a.scope+'/'+str(a.shard));check_code();cases=population_cases(a.population)[a.shard::a.shards];cases=cases[:a.limit] if a.limit else cases;out=IL/'score_workers'/a.population/a.scope/f'shard{a.shard:03d}';out.mkdir(parents=True,exist_ok=True)
 if (out/'COMPLETE.json').exists():return
 begin=time.monotonic()
 for attempt in range(3):
  rows=[]
  try:
   with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn'),initializer=initialize,initargs=(a.population,)) as pool:
    futures=[pool.submit(score_case,c) for c in cases]
    for future in concurrent.futures.as_completed(futures):rows.append(future.result());atomic(out/'LIVE.json',dict(time=stamp(),done=len(rows),total=len(cases),seconds=time.monotonic()-begin,attempt=attempt))
   break
  except Exception as error:
   atomic(out/f'ERROR_ATTEMPT{attempt}.json',dict(time=stamp(),error=repr(error),traceback=traceback.format_exc()))
   transient=isinstance(error,concurrent.futures.process.BrokenProcessPool) or any(k in str(error).lower() for k in ['disk i/o','stale file','input/output'])
   if not transient or attempt==2:raise
   time.sleep(3*(attempt+1))
 atomic(out/'COMPLETE.json',dict(status='COMPLETE_NV2_ORIGINAL_IL_METRIC_SHARD',time=stamp(),population=a.population,scenes=len(rows),engineering_only=bool(a.limit)),True);print('IL_METRIC_SHARD_DONE',a.population,a.shard,len(rows),flush=True)

def merge(pop):
 setup('IL_merge/'+pop);check_code();import numpy as np,pandas as pd
 from navsim.planning.script.run_pdm_score_one_stage import infer_start_adjacent_mapping,compute_final_scores
 from nv2_fast_ec import aggregate
 cases=population_cases(pop);raw=[]
 for case in cases:
  d=read(IL/'scores'/pop/case['token']/'COMPLETE.json');assert d['records']==5 and sha(d['raw']['path'])==d['raw']['sha256'];raw.extend(retry(lambda:pickle.load(open(d['raw']['path'],'rb'))))
 frame=pd.DataFrame(raw);out=IL/'summary'/pop;out.mkdir(parents=True,exist_ok=True);rows=[];noises=[]
 for noise in range(5):
  f=frame[frame['noise']==noise].copy();assert len(f)==len(cases) and f['token'].nunique()==len(cases);extra={}
  if pop=='NAVHARD':
   from navsim.planning.script.run_pdm_score import create_scene_aggregators,calculate_individual_mapping_scores
   mapping={(a,b):[tuple(p) for p in pairs] for a,b,pairs in read(ROOT/'resources/NAVHARD_CASES.json')['mapping']};final=compute_final_scores(create_scene_aggregators(mapping,f,sampling()));total,s1,s2=calculate_individual_mapping_scores(final[['token','weight','score']],mapping);value=float(total['score']*100);extra=dict(stage_one=float(s1['score']*100),stage_two=float(s2['score']*100))
  else:final=compute_final_scores(aggregate(infer_start_adjacent_mapping(f),f,sampling()));value=float(final['score'].mean()*100);extra['EC_available']=int(final['two_frame_extended_comfort'].notna().sum())
  assert np.isfinite(final['score']).all();p=out/f'IL_BASE_S{noise}.csv';final.sort_values('token').to_csv(p,index=False);rows.append(dict(noise=noise,ePDMS=value,scenes=len(cases),CSV=ref(p),**extra));noises.append(value)
 base=read(ROOT/f'summary/{"NAVHARD_TWO_STAGE" if pop=="NAVHARD" else pop}/COMPLETE.json')['mean5']['BASE'];atomic(out/'COMPLETE.json',dict(status='COMPLETE_NV2_ORIGINAL_IL_POPULATION',time=stamp(),population=pop,scenes=len(cases),rows=rows,mean5=dict(IL_BASE=float(np.mean(noises)),RL_BASE=base,delta_IL_RL=float(np.mean(noises)-base)),original_unmodified_IL=True),True);print('IL_POPULATION',pop,np.mean(noises),'RL',base,flush=True)

def audit(pop):
 setup('IL_audit/'+pop);check_code();import numpy as np,pandas as pd
 from nv2_accept import formula
 summary=read(IL/f'summary/{pop}/COMPLETE.json');cases=population_cases(pop);tokens=sorted(c['token'] for c in cases);values=[];base=[];frames=[];bf=[]
 for row in summary['rows']:
  assert sha(row['CSV']['path'])==row['CSV']['sha256'];f=pd.read_csv(row['CSV']['path'],float_precision='round_trip').sort_values('token');assert f['token'].tolist()==tokens and f['valid'].all();assert abs(formula(f)-f['score']).max()<1e-12
  refpop='NAVHARD_TWO_STAGE' if pop=='NAVHARD' else pop;b=pd.read_csv(ROOT/f'summary/{refpop}/BASE_S{row["noise"]}.csv',float_precision='round_trip').sort_values('token');assert b['token'].tolist()==tokens;frames.append(f);bf.append(b)
  if pop=='NAVHARD':
   from navsim.planning.script.run_pdm_score import calculate_individual_mapping_scores
   mapping={(a,p):[tuple(v) for v in pairs] for a,p,pairs in read(ROOT/'resources/NAVHARD_CASES.json')['mapping']};value=float(calculate_individual_mapping_scores(f[['token','weight','score']],mapping)[0]['score']*100);bv=float(calculate_individual_mapping_scores(b[['token','weight','score']],mapping)[0]['score']*100)
  else:value=float(f['score'].mean()*100);bv=float(b['score'].mean()*100)
  assert abs(value-row['ePDMS'])<1e-9;values.append(value);base.append(bv)
 assert abs(np.mean(values)-summary['mean5']['IL_BASE'])<1e-9 and abs(np.mean(base)-summary['mean5']['RL_BASE'])<1e-9
 if pop=='NAVHARD':
  paired=[];sessions=[];by={c['token']:c for c in cases}
  for now,previous,pairs in read(ROOT/'resources/NAVHARD_CASES.json')['mapping']:
   one={(now,previous):[tuple(p) for p in pairs]};tokens={now,previous,*[t for pair in pairs for t in pair]};v=[]
   for ff in [frames,bf]:v.append(np.mean([float(calculate_individual_mapping_scores(f.loc[f['token'].isin(tokens),['token','weight','score']],one)[0]['score'])*100 for f in ff]))
   paired.append(v[0]-v[1]);sessions.append('_'.join(by[now]['log_name'].split('_')[:-2]))
  delta=np.asarray(paired)
 else:
  delta=100*np.mean([f['score'].to_numpy()-b['score'].to_numpy() for f,b in zip(frames,bf)],axis=0);sessions=np.asarray(read(ROOT/'resources/DATA.json')['sessions'])[frames[0]['index'].to_numpy(dtype=int)]
 assert abs(delta.mean()-(np.mean(values)-np.mean(base)))<1e-9;names,inv=np.unique(sessions,return_inverse=True);counts=np.bincount(inv);sums=np.bincount(inv,weights=delta);rng=np.random.default_rng(110230);boot=rng.multinomial(len(names),np.full(len(names),1/len(names)),4000);samples=(boot@sums)/(boot@counts)
 fields=['no_at_fault_collisions','drivable_area_compliance','driving_direction_compliance','traffic_light_compliance','time_to_collision_within_bound','ego_progress','lane_keeping','history_comfort','two_frame_extended_comfort'];metrics={label:{k:float(np.nanmean(np.concatenate([f[k].to_numpy() for f in ff]))) for k in fields} for label,ff in [('IL',frames),('RL',bf)]}
 atomic(IL/f'audit/{pop}/COMPLETE.json',dict(status='PASS_NV2_ORIGINAL_IL_FULL_POPULATION',time=stamp(),population=pop,scenes=len(cases),IL=float(np.mean(values)),RL=float(np.mean(base)),delta=float(np.mean(values)-np.mean(base)),collection_sessions=len(names),session_bootstrap_95CI=np.quantile(samples,[.025,.975]).tolist(),metrics=metrics,all_S0_S4_and_formula_checked=True,summary=ref(IL/f'summary/{pop}/COMPLETE.json')),True);print('IL_POPULATION_ACCEPTED',pop,np.mean(values),np.mean(base),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['worker','merge','audit']);p.add_argument('--population',default='TEST');p.add_argument('--scope',default='formal');p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=12);p.add_argument('--workers',type=int,default=32);p.add_argument('--limit',type=int,default=0);a=p.parse_args();{'worker':lambda:worker(a),'merge':lambda:merge(a.population),'audit':lambda:audit(a.population)}[a.action]()
