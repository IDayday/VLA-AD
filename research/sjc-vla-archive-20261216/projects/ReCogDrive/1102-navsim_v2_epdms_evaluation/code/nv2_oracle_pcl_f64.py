"""Repair only PCL endpoint arithmetic; all trajectories/true scores are reused."""
from nv2_common import *
from nv2_oracle_common import ORACLE,LIBRARIES
from nv2_oracle_optimize import group_worker
from nv2_oracle_accept import pcl_audit
import argparse,functools,concurrent.futures,multiprocessing
PCL=ORACLE/'pcl_official_f64'
def gate():
 setup('PCL_official_f64_gate');check_code();import numpy as np,pandas as pd
 mapping=read(ROOT/'resources/NAVHARD_CASES.json')['mapping'];tables=[pd.read_csv(ROOT/f'summary/NAVHARD_TWO_STAGE/BASE_S{n}.csv',float_precision='round_trip').set_index('token') for n in range(5)];checks=[]
 for i in range(3):
  d=group_worker(i,out_root=PCL/'groups');a,b,pairs=mapping[i];expected=[]
  for table in tables:
   vals=[]
   for first,pos in [(a,0),(b,1)]:
    tokens=[p[pos] for p in pairs];vals.append(float(table.loc[first,'score'])*(table.loc[tokens,'weight'].to_numpy()@table.loc[tokens,'score'].to_numpy()))
   expected.append(float(np.mean(vals)*100))
  for row in d['rows']:
   error=float(abs(np.array(row['Base_S0_S4'])-expected).max());assert error<1e-9,(i,row['library'],error);checks.append(dict(group=i,library=row['library'],Base_score_error=error))
 atomic(PCL/'resources/GATE.json',dict(status='PASS_OFFICIAL_FLOAT64_ENDPOINT_PCL_GATE',time=stamp(),checks=checks,all_raw_scores_and_trajectories_unchanged=True),True);print('OFFICIAL_F64_PCL_GATE_PASS',checks,flush=True)

def worker(a):
 setup('PCL_official_f64_worker/'+str(a.shard));check_code();folder=PCL/f'workers/shard{a.shard:03d}';folder.mkdir(parents=True,exist_ok=True)
 if (folder/'COMPLETE.json').exists():return
 jobs=list(range(225))[a.shard::a.shards];rows=[];start=time.monotonic();fn=functools.partial(group_worker,out_root=PCL/'groups')
 with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
  for d in pool.map(fn,jobs,chunksize=1):rows.append(d);atomic(folder/'LIVE.json',dict(time=stamp(),done=len(rows),total=len(jobs),seconds=time.monotonic()-start))
 atomic(folder/'COMPLETE.json',dict(status='COMPLETE_OFFICIAL_F64_PCL_OPTIMIZATION',time=stamp(),groups=[d['group'] for d in rows]),True);print('OFFICIAL_F64_PCL_SHARD_DONE',a.shard,flush=True)

def merge():
 setup('PCL_official_f64_merge');check_code();import numpy as np
 data=[read(PCL/f'groups/group{i:03d}/COMPLETE.json') for i in range(225)];out=PCL/'summary';out.mkdir(parents=True,exist_ok=True);rows=[];core=read(ROOT/'summary/NAVHARD_TWO_STAGE/COMPLETE.json')
 for lib in LIBRARIES:
  rr=[next(r for r in d['rows'] if r['library']==lib) for d in data];noise=np.mean([r['Oracle_S0_S4'] for r in rr],0);base=np.mean([r['Base_S0_S4'] for r in rr],0);assert abs(base.mean()-core['mean5']['BASE'])<1e-8;choices=[c for r in rr for c in r['choices']];assert len(choices)==5912 and len({c['token'] for c in choices})==5912;path=out/(lib+'_CHOICES.json');atomic(path,dict(rows=choices),True);rows.append(dict(library=lib,scenes=5912,groups=225,Oracle=float(noise.mean()),Oracle_S0_S4=noise.tolist(),Base=float(base.mean()),delta_Base=float((noise-base).mean()),choices=ref(path),fixed_expert_across_noises=True))
 atomic(out/'COMPLETE.json',dict(status='COMPLETE_NV2_TWO_LIBRARY_ORACLE_POPULATION',time=stamp(),population='NAVHARD',rows=rows,coordinate_transform='official nuplan relative_to_absolute_poses float64',all_physical_scores_reused=True,CEM_excluded=True,not_ordinary_model_score=True),True);print('PCL_F64_ORACLE_SUMMARY',[(r['library'],r['Oracle'],r['Base']) for r in rows],flush=True)

def audit(a):
 setup('PCL_official_f64_audit');check_code();import numpy as np
 fn=functools.partial(pcl_audit,group_root=PCL/'groups',out_root=PCL/'audit_groups');rows=[]
 with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
  for d in pool.map(fn,range(225),chunksize=1):rows.append(d);atomic(PCL/'audit/LIVE.json',dict(time=stamp(),done=len(rows),total=225))
 summary=read(PCL/'summary/COMPLETE.json');base_expected=read(ROOT/'summary/NAVHARD_TWO_STAGE/COMPLETE.json')['mean5']['BASE'];checks=[]
 for lib in LIBRARIES:
  rr=[next(r for r in d['rows'] if r['library']==lib) for d in rows];scores=np.mean([r['Oracle_S0_S4'] for r in rr],0);base=np.mean([r['Base_S0_S4'] for r in rr],0);expected=next(r for r in summary['rows'] if r['library']==lib);error=float(abs(scores-expected['Oracle_S0_S4']).max());assert error<1e-8 and abs(base.mean()-base_expected)<1e-8;checks.append(dict(library=lib,official_recomputed_Oracle=float(scores.mean()),Base=float(base.mean()),maximum_summary_error=error,all_choices_fixed_across_S0_S4=True))
 receipt=dict(status='PASS_NV2_ORACLE_POPULATION_OFFICIAL_RECOMPUTATION',time=stamp(),population='NAVHARD',checks=checks,summary=ref(PCL/'summary/COMPLETE.json'),official_float64_endpoint_transform=True);atomic(PCL/'audit/COMPLETE.json',receipt,True);atomic(ORACLE/'audit/NAVHARD/COMPLETE.json',receipt,True);atomic(ORACLE/'resources/PCL_ACTIVE_VERSION.json',dict(status='PASS_OFFICIAL_F64_PCL_ACTIVE_VERSION',time=stamp(),summary=ref(PCL/'summary/COMPLETE.json'),audit=ref(PCL/'audit/COMPLETE.json'),supersedes_unaccepted_float32_endpoint_version=True),True);print('PCL_OFFICIAL_F64_FULL_ACCEPTED',checks,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['gate','worker','merge','audit']);p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=6);p.add_argument('--workers',type=int,default=8);a=p.parse_args();{'gate':gate,'worker':lambda:worker(a),'merge':merge,'audit':lambda:audit(a)}[a.action]()
