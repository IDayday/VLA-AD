from nv2_common import *
from nv2_oracle_common import ORACLE,bank_indices,LIBRARIES
from nv2_oracle_math import factors,paired_ec,pair_rewards,solve_chain,solve_group,endpoints,gaussian_weights
import argparse,concurrent.futures,multiprocessing

def pack(population,token):
 import numpy as np
 d=read(ORACLE/'scores'/population/token/'COMPLETE.json')
 def load():
  with np.load(d['artifact']['path']) as z:return {k:z[k].copy() for k in ['components','states','trajectories']}
 return d,retry(load)

def log_worker(task):
 setup('oracle_DP/'+str(os.getpid()));import numpy as np
 population,job=task;records=[pack(population,r['token']) for r in job['rows']];records.sort(key=lambda r:r[0]['start_time']);out=ORACLE/'optimized_logs'/population/Path(job['log']).stem;out.mkdir(parents=True,exist_ok=True)
 if (out/'COMPLETE.json').exists():return read(out/'COMPLETE.json')
 rows=[]
 for library,select in bank_indices().items():
  components=[z['components'][select] for d,z in records];states=[z['states'][select] for d,z in records];oracle_sum=np.zeros(5);base_sum=np.zeros(5);fixed_sum=np.zeros((9,5));chosen=[];chains=[];begin=0
  for j in range(1,len(records)+1):
   if j==len(records) or records[j][0]['start_time']-records[j-1][0]['start_time']>.55:chains.append((begin,j));begin=j
  for start,end in chains:
   p,n=factors(components[start]);root=p*n/14;edges=[]
   for j in range(start+1,end):
    ec=paired_ec(states[j],states[j-1],records[j][0]['start_time']-records[j-1][0]['start_time']);edges.append(pair_rewards(components[j],components[j-1],ec)[0])
   choice,value,noise=solve_chain(root,edges);oracle_sum+=noise;base_sum+=root[0]+sum((edge[0,0] for edge in edges),np.zeros(5));fixed_sum+=root+sum((np.stack([edge[k,k] for k in range(9)]) for edge in edges),np.zeros((9,5)))
   for k,j in enumerate(range(start,end)):
    realized=root[choice[k]] if k==0 else edges[k-1][choice[k-1],choice[k]];chosen.append(dict(index=records[j][0]['index'],token=records[j][0]['token'],expert=int(choice[k]),scores_S0_S4=(realized*100).tolist()))
  assert oracle_sum.mean()>=base_sum.mean()-1e-10;path=out/(library+'_CHOICES.json');atomic(path,dict(rows=chosen),True);rows.append(dict(library=library,scenes=len(records),oracle_sum_S0_S4=(100*oracle_sum).tolist(),Base_sum_S0_S4=(100*base_sum).tolist(),fixed_sum_S0_S4=(100*fixed_sum).tolist(),choice=ref(path),chains=len(chains)))
 d=dict(status='COMPLETE_NV2_ORACLE_LOG_OPTIMUM',time=stamp(),population=population,log=job['log'],scenes=len(records),rows=rows);atomic(out/'COMPLETE.json',d,True);return d

def group_worker(index,out_root=None):
 setup('oracle_PCL/'+str(os.getpid()));import numpy as np
 mapping=read(ROOT/'resources/NAVHARD_CASES.json')['mapping'][index];now,previous,second_pairs=mapping;tokens=[now,previous,*[t for pair in second_pairs for t in pair]];packs={t:pack('NAVHARD',t) for t in tokens};out=(Path(out_root) if out_root is not None else ORACLE/'optimized_groups')/f'group{index:03d}';out.mkdir(parents=True,exist_ok=True)
 if (out/'COMPLETE.json').exists():return read(out/'COMPLETE.json')
 results=[]
 for library,select in bank_indices().items():
  dn,zn=packs[now];dp,zp=packs[previous];ec=paired_ec(zn['states'][select],zp['states'][select],dn['start_time']-dp['start_time']);first_now,first_previous=pair_rewards(zn['components'][select],zp['components'][select],ec);rewards=[];starts_now=[];starts_previous=[]
  for sn,sp in second_pairs:
   d1,z1=packs[sn];d2,z2=packs[sp];ec=paired_ec(z1['states'][select],z2['states'][select],d1['start_time']-d2['start_time']);rewards.append(pair_rewards(z1['components'][select],z2['components'][select],ec));starts_now.append(d1['initial_pose'][:2]);starts_previous.append(d2['initial_pose'][:2])
  wn=gaussian_weights(endpoints(zn['trajectories'][select],dn['initial_pose']),starts_now);wp=gaussian_weights(endpoints(zp['trajectories'][select],dp['initial_pose']),starts_previous);answer=solve_group(first_now,first_previous,rewards,wn,wp);base=np.zeros(5)
  for j,(rn,rp) in enumerate(rewards):base+=.5*(first_now[0,0]*wn[0,:,j]*rn[0,0]+first_previous[0,0]*wp[0,:,j]*rp[0,0])
  assert answer['per_noise'].mean()>=base.mean()-1e-10;choices=[dict(token=now,expert=answer['first_now']),dict(token=previous,expert=answer['first_previous'])]
  for (sn,sp),(a,b) in zip(second_pairs,answer['second_choices']):choices.extend([dict(token=sn,expert=a),dict(token=sp,expert=b)])
  results.append(dict(library=library,Oracle=float(answer['objective']*100),Oracle_S0_S4=(answer['per_noise']*100).tolist(),Base_S0_S4=(base*100).tolist(),choices=choices,first_expert_pair=[answer['first_now'],answer['first_previous']]))
 d=dict(status='COMPLETE_NV2_ORACLE_PCL_GROUP_OPTIMUM',time=stamp(),group=index,rows=results);atomic(out/'COMPLETE.json',d,True);return d

def worker(a):
 setup('oracle_optimizer/'+a.population+'/'+str(a.shard));check_code()
 jobs=list(range(len(read(ROOT/'resources/NAVHARD_CASES.json')['mapping'])))[a.shard::a.shards] if a.population=='NAVHARD' else [(a.population,j) for j in read(ROOT/'resources'/f'{a.population}_LOGS.json')['jobs'][a.shard::a.shards]];jobs=jobs[:a.limit] if a.limit else jobs;out=ORACLE/'optimizer_workers'/a.population/a.scope/f'shard{a.shard:03d}';out.mkdir(parents=True,exist_ok=True)
 if (out/'COMPLETE.json').exists():return
 fn=group_worker if a.population=='NAVHARD' else log_worker;rows=[];begin=time.monotonic()
 with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
  futures=[pool.submit(fn,j) for j in jobs]
  for future in concurrent.futures.as_completed(futures):rows.append(future.result());atomic(out/'LIVE.json',dict(time=stamp(),done=len(rows),total=len(jobs),seconds=time.monotonic()-begin))
 atomic(out/'COMPLETE.json',dict(status='COMPLETE_NV2_ORACLE_OPTIMIZATION_SHARD',time=stamp(),population=a.population,jobs=len(rows),engineering_only=bool(a.limit)),True);print('ORACLE_OPTIMIZED',a.population,a.shard,len(rows),flush=True)

def merge(a):
 setup('oracle_merge/'+a.population);check_code();import numpy as np
 out=ORACLE/'summary'/a.population;out.mkdir(parents=True,exist_ok=True);rows=[]
 if a.population=='NAVHARD':
  data=[read(ORACLE/'optimized_groups'/f'group{i:03d}/COMPLETE.json') for i in range(225)]
  for library in LIBRARIES:
   rr=[next(r for r in d['rows'] if r['library']==library) for d in data];noise=np.mean([r['Oracle_S0_S4'] for r in rr],0);base=np.mean([r['Base_S0_S4'] for r in rr],0);choices=[c for r in rr for c in r['choices']];assert len(choices)==5912 and len({c['token'] for c in choices})==5912;path=out/(library+'_CHOICES.json');atomic(path,dict(rows=choices),True);rows.append(dict(library=library,scenes=5912,groups=225,Oracle=float(noise.mean()),Oracle_S0_S4=noise.tolist(),Base=float(base.mean()),delta_Base=float((noise-base).mean()),choices=ref(path),fixed_expert_across_noises=True))
 else:
  jobs=read(ROOT/'resources'/f'{a.population}_LOGS.json')['jobs'];data=[read(ORACLE/'optimized_logs'/a.population/Path(j['log']).stem/'COMPLETE.json') for j in jobs];total=sum(d['scenes'] for d in data);assert total==len(read(ROOT/'resources/DATA.json')['indices'][a.population])
  for library in LIBRARIES:
   rr=[next(r for r in d['rows'] if r['library']==library) for d in data];noise=np.sum([r['oracle_sum_S0_S4'] for r in rr],0)/total;base=np.sum([r['Base_sum_S0_S4'] for r in rr],0)/total;fixed=np.sum([r['fixed_sum_S0_S4'] for r in rr],0)/total;choices=[c for r in rr for c in read(r['choice']['path'])['rows']];assert len(choices)==total and len({r['token'] for r in choices})==total;choices.sort(key=lambda r:r['index']);path=out/(library+'_CHOICES.json');atomic(path,dict(rows=choices),True);rows.append(dict(library=library,scenes=total,Oracle=float(noise.mean()),Oracle_S0_S4=noise.tolist(),Base=float(base.mean()),delta_Base=float((noise-base).mean()),best_fixed_expert=int(fixed.mean(1).argmax()),best_fixed_ePDMS=float(fixed.mean(1).max()),choices=ref(path),fixed_expert_across_noises=True,adjacent_chain_optimization=True))
  expected=read(ROOT/f'summary/{a.population}/COMPLETE.json')['mean5']['BASE'];assert all(abs(r['Base']-expected)<1e-8 for r in rows),(expected,rows)
 atomic(out/'COMPLETE.json',dict(status='COMPLETE_NV2_TWO_LIBRARY_ORACLE_POPULATION',time=stamp(),population=a.population,rows=rows,CEM_excluded=True,not_ordinary_model_score=True),True);print('ORACLE_SUMMARY',a.population,[(r['library'],r['Oracle']) for r in rows],flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['worker','merge']);p.add_argument('--population',default='TEST',choices=['TEST','TRAIN','TUNE','NAVHARD']);p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=24);p.add_argument('--workers',type=int,default=8);p.add_argument('--scope',default='formal');p.add_argument('--limit',type=int,default=0);a=p.parse_args();worker(a) if a.action=='worker' else merge(a)
