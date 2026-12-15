"""Score the fixed non-CEM policy, reusing only exactly identical old outputs."""
from nv2_common import *
from nv2_main_assets import MAIN
import argparse,pickle,lzma,concurrent.futures,multiprocessing,traceback
def initialize(pop):
 setup('noncem_score/'+pop+'/'+str(os.getpid()));import numpy as np
 global SIM,SCORER,TRAFFIC,POP,CHOICES
 POP=pop;SIM,SCORER,TRAFFIC=scoring();CHOICES=None
 if pop=='NAVHARD':
  from omegaconf import OmegaConf
  from hydra.utils import instantiate
  TRAFFIC=instantiate(OmegaConf.load(V2/'navsim/planning/script/config/common/traffic_agents_policy/navsim_IDM_traffic_agents.yaml').reactive,sampling())
 else:CHOICES=np.load(MAIN/'choices/formal/SCORES.npz')['choice']
def process(row):
 import numpy as np
 from navsim.common.dataclasses import Trajectory
 from navsim.evaluate.pdm_score import pdm_score
 from nuplan.common.actor_state.state_representation import StateSE2
 from nuplan.common.geometry.convert import relative_to_absolute_poses
 folder=MAIN/'results'/POP/row['token'];receipt=folder/'COMPLETE.json'
 if receipt.exists():return read(receipt)
 if POP=='NAVHARD':
  source=read(ROOT/'navhard/scores'/row['token']/'COMPLETE.json');pred=np.load(MAIN/'navhard/predictions'/row['token']/'TRAJECTORIES.npz');choice=int(pred['choice']);plans=pred['selected'];cachepath=ROOT/'metric_cache_navhard_v2'/row['log_name']/'unknown'/row['token']/'metric_cache.pkl';previous=np.load(ROOT/'navhard/predictions'/row['token']/'TRAJECTORIES.npz')
 else:
  source=read(ROOT/'results'/POP/f'case{row["index"]:06d}/COMPLETE.json');choice=int(CHOICES[row['index']]);plans=np.array(np.load(B8/'cache/candidates/D_C8_double/TRAJECTORIES.npy',mmap_mode='r')[row['index'],choice]);cachepath=Path(source['cache']);previous=np.load(ROOT/'results'/POP/f'case{row["index"]:06d}'/'TRAJECTORIES.npz')
 assert plans.shape==(5,8,3);old=retry(lambda:pickle.load(open(source['raw']['path'],'rb')));by_mode={(r['mode'],r['noise']):r for r in old};memo={}
 for mode,key in [('BASE','base'),('BEST_FRONT','selected')]:
  for n,p in enumerate(previous[key]):memo[p.tobytes()]=by_mode[(mode,n)]
 cache=retry(lambda:pickle.load(lzma.open(cachepath,'rb')));records=[];reused=0
 for noise,plan in enumerate(plans):
  key=plan.tobytes()
  if key in memo:d=dict(memo[key]);reused+=1
  else:
   score,states=pdm_score(cache,Trajectory(plan),sampling(),SIM,SCORER,TRAFFIC);d=score.iloc[0].to_dict();d.update(log_name=cache.log_name,frame_type=cache.scene_type,start_time=cache.timepoint.time_s,ego_simulated_states=states)
  endpoint=relative_to_absolute_poses(cache.ego_state.rear_axle,[StateSE2(*plan[-1])])[0];d.update(token=row['token'],index=row['index'],mode='MAIN_FRONT',noise=noise,choice=choice,valid=True,endpoint_x=endpoint.x,endpoint_y=endpoint.y,start_point_x=cache.ego_state.rear_axle.x,start_point_y=cache.ego_state.rear_axle.y);assert np.isfinite(d['pdm_score']) and np.isfinite(d['ego_simulated_states']).all();records.append(d)
 folder.mkdir(parents=True,exist_ok=True);path=folder/'RAW.pkl';temp=path.with_suffix('.tmp');temp.write_bytes(pickle.dumps(records,protocol=pickle.HIGHEST_PROTOCOL));os.replace(temp,path);d=dict(status='COMPLETE_NV2_NON_CEM_SCORED_SCENE',time=stamp(),population=POP,index=row['index'],token=row['token'],choice=choice,records=5,exact_reused=reused,raw=ref(path),Base_source=ref(Path(source['raw']['path'])),cache=str(cachepath));atomic(receipt,d,True);return d

def worker(a):
 setup('noncem_score_pool/'+a.population+'/'+str(a.shard));check_code()
 cases=read(ROOT/'resources/NAVHARD_CASES.json')['cases'][a.shard::a.shards] if a.population=='NAVHARD' else [r for j in read(ROOT/f'resources/{a.population}_LOGS.json')['jobs'][a.shard::a.shards] for r in j['rows']];cases=cases[:a.limit] if a.limit else cases;out=MAIN/'workers'/a.population/a.scope/f'shard{a.shard:03d}';out.mkdir(parents=True,exist_ok=True)
 if (out/'COMPLETE.json').exists():return
 rows=[];start=time.monotonic()
 with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn'),initializer=initialize,initargs=(a.population,)) as pool:
  futures=[pool.submit(process,row) for row in cases]
  for future in concurrent.futures.as_completed(futures):
   try:rows.append(future.result())
   except BaseException as error:atomic(out/'FUTURE_ERROR.json',dict(time=stamp(),error=repr(error),traceback=traceback.format_exc(),processes=[dict(pid=p.pid,exitcode=p.exitcode) for p in (pool._processes or {}).values()]));raise
   atomic(out/'LIVE.json',dict(time=stamp(),done=len(rows),total=len(cases),seconds=time.monotonic()-start))
 atomic(out/'COMPLETE.json',dict(status='COMPLETE_NV2_NON_CEM_SCORE_SHARD',time=stamp(),population=a.population,scenes=len(rows),engineering_only=bool(a.limit)),True);print('NON_CEM_SCORE_SHARD_DONE',a.population,a.shard,len(rows),flush=True)

def merge(pop):
 setup('noncem_merge/'+pop);check_code();import numpy as np,pandas as pd
 cases=read(ROOT/'resources/NAVHARD_CASES.json')['cases'] if pop=='NAVHARD' else [r for job in read(ROOT/f'resources/{pop}_LOGS.json')['jobs'] for r in job['rows']];records=[]
 for row in cases:
  d=read(MAIN/'results'/pop/row['token']/'COMPLETE.json');assert sha(d['raw']['path'])==d['raw']['sha256'];records+=retry(lambda:pickle.load(open(d['raw']['path'],'rb')))
 frame=pd.DataFrame(records);out=MAIN/'summary'/pop;out.mkdir(parents=True,exist_ok=True);rows=[]
 for noise in range(5):
  raw=frame[frame['noise']==noise].copy();assert len(raw)==len(cases) and raw['token'].nunique()==len(cases)
  if pop=='NAVHARD':
   from navsim.planning.script.run_pdm_score import create_scene_aggregators,compute_final_scores,calculate_individual_mapping_scores
   mapping={(a,b):[tuple(p) for p in pairs] for a,b,pairs in read(ROOT/'resources/NAVHARD_CASES.json')['mapping']};final=compute_final_scores(create_scene_aggregators(mapping,raw,sampling()));total,s1,s2=calculate_individual_mapping_scores(final[['token','weight','score']],mapping);value=float(total['score']*100);extra=dict(stage_one=float(s1['score']*100),stage_two=float(s2['score']*100))
  else:
   from navsim.planning.script.run_pdm_score_one_stage import infer_start_adjacent_mapping,compute_final_scores
   from nv2_fast_ec import aggregate
   final=compute_final_scores(aggregate(infer_start_adjacent_mapping(raw),raw,sampling()));value=float(final['score'].mean()*100);extra=dict(EC_available=int(final['two_frame_extended_comfort'].notna().sum()))
  assert np.isfinite(final['score']).all();path=out/f'MAIN_FRONT_S{noise}.csv';final.sort_values('token').to_csv(path,index=False);rows.append(dict(noise=noise,ePDMS=value,scenes=len(cases),CSV=ref(path),**extra))
 core=read(ROOT/f'summary/{"NAVHARD_TWO_STAGE" if pop=="NAVHARD" else pop}/COMPLETE.json');score=float(np.mean([r['ePDMS'] for r in rows]));atomic(out/'COMPLETE.json',dict(status='COMPLETE_NV2_NON_CEM_POLICY_POPULATION',time=stamp(),population=pop,scenes=len(cases),rows=rows,mean5=dict(BASE=core['mean5']['BASE'],MAIN_FRONT=score,delta=score-core['mean5']['BASE']),library='D_C8_double',no_CEM=True,reporting_role='PAPER_MAIN_ELIGIBLE',fixed_expert_S0_S4=True,Base_source=ref(ROOT/f'summary/{"NAVHARD_TWO_STAGE" if pop=="NAVHARD" else pop}/COMPLETE.json')),True);print('NON_CEM_POPULATION',pop,score,score-core['mean5']['BASE'],flush=True)
def smoke():
 initialize('TEST');import numpy as np
 wanted=set(sorted(read(ROOT/'resources/DATA.json')['indices']['TEST'])[:2]);cases=[r for j in read(ROOT/'resources/TEST_LOGS.json')['jobs'] for r in j['rows'] if r['index'] in wanted];rows=[process(r) for r in cases]
 for row in rows:
  raw=pickle.load(open(row['raw']['path'],'rb'));assert len(raw)==5 and all(r['choice']==row['choice'] for r in raw)
  for r in raw:assert np.isfinite(r['pdm_score']) and np.isfinite(r['ego_simulated_states']).all()
 atomic(MAIN/'resources/DSW_SCORE_GATE.json',dict(status='PASS_NV2_NON_CEM_SCORING_DSW',time=stamp(),rows=rows,official_v2_cache_reused=True),True);print('NON_CEM_SCORE_DSW_PASS',flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['worker','merge','smoke']);p.add_argument('--population',default='TEST',choices=['TEST','TRAIN','TUNE','NAVHARD']);p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=12);p.add_argument('--workers',type=int,default=16);p.add_argument('--scope',default='formal');p.add_argument('--limit',type=int,default=0);a=p.parse_args();worker(a) if a.action=='worker' else smoke() if a.action=='smoke' else merge(a.population)
