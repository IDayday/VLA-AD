"""Score actual frozen candidates individually; preserve the official EP reference."""
from nv2_common import *
import argparse,pickle,lzma,copy,concurrent.futures,multiprocessing,traceback
from nv2_oracle_common import FIELDS,real_catalogue

def initialize(kind):
 setup('oracle_score/'+kind+'/'+str(os.getpid()))
 global SIM,SCORER,TRAFFIC,KIND
 KIND=kind;SIM,SCORER,TRAFFIC=scoring()
 if kind=='NAVHARD':
  from hydra.utils import instantiate
  from omegaconf import OmegaConf
  TRAFFIC=instantiate(OmegaConf.load(V2/'navsim/planning/script/config/common/traffic_agents_policy/navsim_IDM_traffic_agents.yaml').reactive,sampling())

def process(row):
 import numpy as np
 from navsim.common.dataclasses import Trajectory
 from navsim.evaluate.pdm_score import pdm_score
 folder=ROOT/'oracle/scores'/KIND/row['token'];receipt=folder/'COMPLETE.json'
 if receipt.exists():return read(receipt)
 if KIND=='NAVHARD':
  source=read(ROOT/'navhard/scores'/row['token']/'COMPLETE.json');cachepath=ROOT/'metric_cache_navhard_v2'/row['log_name']/'unknown'/row['token']/'metric_cache.pkl';candidate=read(ROOT/'oracle/navhard_candidates'/row['token']/'COMPLETE.json');plans=np.load(candidate['artifact']['path'])['trajectories']
 else:
  source=read(ROOT/'results'/KIND/f'case{row["index"]:06d}/COMPLETE.json');cachepath=Path(source['cache']);plans=real_catalogue(row)
 assert plans.shape==(30,5,8,3) and np.isfinite(plans).all();cache=retry(lambda:pickle.load(lzma.open(cachepath,'rb')));old=retry(lambda:pickle.load(open(source['raw']['path'],'rb')));by_mode={(r['mode'],r['noise']):r for r in old};memo={};components=[];states=[];reuse=0;calls=0
 # Reuse exact Base and selected-branch coordinates only, never approximate plans.
 if KIND=='NAVHARD':prior=np.load(ROOT/'navhard/predictions'/row['token']/'TRAJECTORIES.npz')
 else:prior=np.load(ROOT/'results'/KIND/f'case{row["index"]:06d}'/'TRAJECTORIES.npz')
 for mode,key in [('BASE','base'),('BEST_FRONT','selected')]:
  for n,plan in enumerate(prior[key]):
   r=by_mode[(mode,n)];memo[plan.tobytes()]=(np.array([r[k] for k in FIELDS],dtype='float64'),np.array(r['ego_simulated_states'],copy=True))
 for candidate in plans:
  cc=[];ss=[]
  for plan in candidate:
   key=plan.tobytes()
   if key in memo:c,s=memo[key];reuse+=1
   else:
    # Do not batch candidates into score_proposals: its EP normalization would change.
    score,s=pdm_score(cache,Trajectory(plan),sampling(),SIM,SCORER,TRAFFIC);r=score.iloc[0];c=np.array([r[k] for k in FIELDS],dtype='float64');memo[key]=(c.copy(),s.copy());calls+=1
   assert np.isfinite(c).all() and np.isfinite(s).all();cc.append(c);ss.append(s)
  components.append(cc);states.append(ss)
 components=np.array(components);states=np.array(states);assert components.shape==(30,5,8) and states.shape[:3]==(30,5,41)
 folder.mkdir(parents=True,exist_ok=True);path=folder/'CANDIDATES.npz';tmp=path.with_suffix('.tmp')
 with tmp.open('wb') as f:np.savez(f,components=components,states=states,trajectories=plans)
 os.replace(tmp,path);d=dict(status='COMPLETE_NV2_FOUR_LIBRARY_CANDIDATE_SCORES',time=stamp(),token=row['token'],index=row['index'],population=KIND,log_name=cache.log_name,start_time=cache.timepoint.time_s,initial_pose=[cache.ego_state.rear_axle.x,cache.ego_state.rear_axle.y,cache.ego_state.rear_axle.heading],fields=FIELDS,artifact=ref(path),real_score_calls=calls,exact_reused=reuse,scoring='official reactive IDM' if KIND=='NAVHARD' else 'official log replay',candidatewise_reference=True);atomic(receipt,d,True);return d

def worker(a):
 setup('oracle_scoring_pool/'+a.population+'/'+str(a.shard));check_code()
 if a.population=='NAVHARD':jobs=[dict(rows=[c]) for c in read(ROOT/'resources/NAVHARD_CASES.json')['cases'][a.shard::a.shards]]
 else:jobs=[dict(rows=j['rows'][st:st+8]) for j in read(ROOT/'resources'/f'{a.population}_LOGS.json')['jobs'][a.shard::a.shards] for st in range(0,len(j['rows']),8)]
 cases=[r for j in jobs for r in j['rows']]
 if a.indices:
  allowed={int(i) for i in a.indices.split(',')};cases=[r for j in read(ROOT/'resources'/f'{a.population}_LOGS.json')['jobs'] for r in j['rows'] if r['index'] in allowed];assert len(cases)==len(allowed)
 cases=cases[:a.limit] if a.limit else cases;out=ROOT/'oracle/score_workers'/a.population/a.scope/f'shard{a.shard:03d}';out.mkdir(parents=True,exist_ok=True)
 if (out/'COMPLETE.json').exists():return
 begin=time.monotonic()
 for attempt in range(3):
  rows=[]
  try:
   with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn'),initializer=initialize,initargs=(a.population,)) as pool:
    futures=[pool.submit(process,r) for r in cases]
    for future in concurrent.futures.as_completed(futures):
     rows.append(future.result());atomic(out/'LIVE.json',dict(time=stamp(),done=len(rows),total=len(cases),seconds=time.monotonic()-begin,attempt=attempt))
   break
  except Exception as error:
   atomic(out/f'ATTEMPT{attempt}_ERROR.json',dict(time=stamp(),error=repr(error),traceback=traceback.format_exc()))
   transient=isinstance(error,concurrent.futures.process.BrokenProcessPool) or any(t in str(error).lower() for t in ['disk i/o error','stale file handle','input/output error'])
   if not transient or attempt==2:raise
   time.sleep(3*(attempt+1))
 atomic(out/'COMPLETE.json',dict(status='COMPLETE_NV2_ORACLE_CANDIDATE_SCORE_SHARD',time=stamp(),population=a.population,scenes=len(rows),tokens=[r['token'] for r in rows],engineering_only=bool(a.limit)),True);print('ORACLE_CANDIDATES_SCORED',a.population,a.shard,len(rows),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--population',default='TEST',choices=['TEST','TRAIN','TUNE','NAVHARD']);p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=48);p.add_argument('--workers',type=int,default=16);p.add_argument('--scope',default='formal');p.add_argument('--limit',type=int,default=0);p.add_argument('--indices',default='');worker(p.parse_args())
