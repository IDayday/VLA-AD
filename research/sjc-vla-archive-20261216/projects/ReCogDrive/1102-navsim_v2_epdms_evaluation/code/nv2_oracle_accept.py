"""Re-evaluate selected fixed policies through official aggregation, not DP values."""
from nv2_common import *
from nv2_oracle_common import ORACLE,bank_indices
from nv2_oracle_gate import record
from nv2_oracle_optimize import pack
import argparse,concurrent.futures,multiprocessing

def log_audit(task):
 setup('oracle_audit_log/'+str(os.getpid()));import numpy as np,pandas as pd
 from navsim.planning.script.run_pdm_score_one_stage import infer_start_adjacent_mapping,compute_final_scores
 from navsim.common.enums import SceneFrameType
 from nv2_fast_ec import aggregate
 pop,job=task;folder=ORACLE/'audit_logs'/pop/Path(job['log']).stem;folder.mkdir(parents=True,exist_ok=True)
 if (folder/'COMPLETE.json').exists():return read(folder/'COMPLETE.json')
 source=read(ORACLE/'optimized_logs'/pop/Path(job['log']).stem/'COMPLETE.json');packs={r['token']:pack(pop,r['token']) for r in job['rows']};out=[]
 for lib,select in bank_indices().items():
  expected=next(r for r in source['rows'] if r['library']==lib);choices=read(expected['choice']['path'])['rows'];assert len(choices)==len(packs);scores=[];bases=[]
  for noise in range(5):
   rows=[];base=[]
   for choice in choices:
    meta,z=packs[choice['token']];r=record(meta,z,select[choice['expert']],noise);r['frame_type']=SceneFrameType.ORIGINAL;r['expected']=choice['scores_S0_S4'][noise]/100;rows.append(r);r=record(meta,z,0,noise);r['frame_type']=SceneFrameType.ORIGINAL;base.append(r)
   raw=pd.DataFrame(rows);final=compute_final_scores(aggregate(infer_start_adjacent_mapping(raw),raw,sampling()));assert abs(final['score']-final['expected']).max()<1e-12;scores.append(float(final['score'].sum()*100));b=pd.DataFrame(base);bf=compute_final_scores(aggregate(infer_start_adjacent_mapping(b),b,sampling()));bases.append(float(bf['score'].sum()*100));final.drop(columns=['weighted_metrics','weighted_metrics_array','multiplicative_metrics_prod'],errors='ignore').to_csv(folder/f'{lib}_S{noise}.csv',index=False)
  assert np.max(abs(np.array(scores)-expected['oracle_sum_S0_S4']))<1e-7;assert np.max(abs(np.array(bases)-expected['Base_sum_S0_S4']))<1e-7;out.append(dict(library=lib,scenes=len(choices),Oracle_sum_S0_S4=scores,Base_sum_S0_S4=bases))
 d=dict(status='PASS_NV2_ORACLE_LOG_OFFICIAL_RECOMPUTATION',time=stamp(),population=pop,rows=out);atomic(folder/'COMPLETE.json',d,True);return d

def pcl_audit(index,group_root=None,out_root=None):
 setup('oracle_audit_PCL/'+str(os.getpid()));import numpy as np,pandas as pd
 from navsim.planning.script.run_pdm_score import create_scene_aggregators,compute_final_scores,calculate_individual_mapping_scores
 now,previous,pairs=read(ROOT/'resources/NAVHARD_CASES.json')['mapping'][index];mapping={(now,previous):[tuple(p) for p in pairs]};tokens=[now,previous,*[t for p in pairs for t in p]];folder=(Path(out_root) if out_root is not None else ORACLE/'audit_groups')/f'group{index:03d}';folder.mkdir(parents=True,exist_ok=True)
 if (folder/'COMPLETE.json').exists():return read(folder/'COMPLETE.json')
 source=read((Path(group_root) if group_root is not None else ORACLE/'optimized_groups')/f'group{index:03d}/COMPLETE.json');packs={t:pack('NAVHARD',t) for t in tokens};out=[]
 for lib,select in bank_indices().items():
  expected=next(r for r in source['rows'] if r['library']==lib);choices={r['token']:r['expert'] for r in expected['choices']};assert set(choices)==set(tokens);scores=[];bases=[];first=[];second=[]
  for noise in range(5):
   for mode in ['Oracle','Base']:
    frame=pd.DataFrame([record(*packs[t],select[choices[t]] if mode=='Oracle' else 0,noise) for t in tokens]);final=compute_final_scores(create_scene_aggregators(mapping,frame,sampling()));cols=['token','weight','score'];total,s1,s2=calculate_individual_mapping_scores(final[cols],mapping);v=float(total['score']*100)
    if mode=='Oracle':scores.append(v);first.append(float(s1['score']*100));second.append(float(s2['score']*100));final.to_csv(folder/f'{lib}_S{noise}.csv',index=False)
    else:bases.append(v)
  assert np.max(abs(np.array(scores)-expected['Oracle_S0_S4']))<1e-9;assert np.max(abs(np.array(bases)-expected['Base_S0_S4']))<1e-9;out.append(dict(library=lib,Oracle_S0_S4=scores,Base_S0_S4=bases,stage1_S0_S4=first,stage2_S0_S4=second))
 d=dict(status='PASS_NV2_ORACLE_PCL_GROUP_OFFICIAL_RECOMPUTATION',time=stamp(),group=index,rows=out);atomic(folder/'COMPLETE.json',d,True);return d

def population(a):
 setup('oracle_audit_population/'+a.population);check_code();import numpy as np
 if a.population=='NAVHARD':jobs=list(range(225));fn=pcl_audit
 else:jobs=[(a.population,j) for j in read(ROOT/f'resources/{a.population}_LOGS.json')['jobs']];fn=log_audit
 rows=[];start=time.monotonic();folder=ORACLE/'audit'/a.population;folder.mkdir(parents=True,exist_ok=True)
 with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
  for d in pool.map(fn,jobs,chunksize=1):rows.append(d);atomic(folder/'LIVE.json',dict(time=stamp(),done=len(rows),total=len(jobs),seconds=time.monotonic()-start))
 summary=read(ORACLE/f'summary/{a.population}/COMPLETE.json');core=read(ROOT/f'summary/{"NAVHARD_TWO_STAGE" if a.population=="NAVHARD" else a.population}/COMPLETE.json');checks=[]
 for lib in bank_indices():
  rr=[next(r for r in d['rows'] if r['library']==lib) for d in rows];expected=next(r for r in summary['rows'] if r['library']==lib)
  if a.population=='NAVHARD':score=np.mean([r['Oracle_S0_S4'] for r in rr],0);base=np.mean([r['Base_S0_S4'] for r in rr],0)
  else:n=sum(r['scenes'] for r in rr);score=np.sum([r['Oracle_sum_S0_S4'] for r in rr],0)/n;base=np.sum([r['Base_sum_S0_S4'] for r in rr],0)/n
  error=float(abs(score-np.array(expected['Oracle_S0_S4'])).max());assert error<1e-8;assert abs(base.mean()-core['mean5']['BASE'])<1e-8;assert score.mean()>=base.mean()-1e-10;checks.append(dict(library=lib,official_recomputed_Oracle=float(score.mean()),Base=float(base.mean()),maximum_summary_error=error,all_choices_fixed_across_S0_S4=True))
 atomic(folder/'COMPLETE.json',dict(status='PASS_NV2_ORACLE_POPULATION_OFFICIAL_RECOMPUTATION',time=stamp(),population=a.population,checks=checks),True);print('ORACLE_POPULATION_ACCEPTED',a.population,checks,flush=True)

def final():
 setup('oracle_final_acceptance');check_code();parts=[read(ORACLE/f'audit/{p}/COMPLETE.json') for p in ['TEST','NAVHARD','TRAIN','TUNE']];assert all(d['status']=='PASS_NV2_ORACLE_POPULATION_OFFICIAL_RECOMPUTATION' for d in parts);assert read(ORACLE/'PROTOCOL.json')['CEM_excluded'];active=read(ORACLE/'resources/PCL_ACTIVE_VERSION.json');assert active['status']=='PASS_OFFICIAL_F64_PCL_ACTIVE_VERSION' and sha(active['summary']['path'])==active['summary']['sha256'];assert read(ORACLE/'resources/REAL_GPU_GATE.json')['status'].startswith('PASS_');assert read(ORACLE/'resources/REAL_MATH_GATE.json')['status'].startswith('PASS_');atomic(ORACLE/'ACCEPTANCE.json',dict(status='PASS_NV2_TWO_OLD_LIBRARIES_FULL_ORACLE',time=stamp(),populations=parts,official_selected_policy_aggregation=True,fixed_S0_S4_per_scene=True,CEM_excluded=True),True);print('FULL_TWO_OLD_ORACLES_ACCEPTED',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['population','final']);p.add_argument('--population',default='TEST',choices=['TEST','TRAIN','TUNE','NAVHARD']);p.add_argument('--workers',type=int,default=8);a=p.parse_args();population(a) if a.action=='population' else final()
