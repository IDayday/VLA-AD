"""Reused GT states retain source metric/model labels; no GT replay or rescoring."""
from b13_common import *
import argparse
BASE=ROOT/'stage4_il_v1';FIT=BASE/'expert_fitting'

def collect():
 environment('IL_v1_reused_pair_collection');check_code();import numpy as np
 from b13_il_library import Inputs
 inv=read(BASE/'pairs/REUSE_INVENTORY.json');fresh=read(BASE/'pairs/FRESH_ACCEPTANCE.json');new={r['index']:r for r in fresh.get('rows',[])};parent=read(W/'1024-representation_distillation_diagnosis_batch5/stage2/offline_library/preparation/stage_a_final_factory_v1/ALLTRAIN_PLAN.json');old_pack=read(parent['pair_pack']['path']);rl={}
 for item in old_pack['cases']:
  c=read(item['path']);rl[c['token']]=(c,item)
 inputs=Inputs(RUN/'input_cache_post/v1/COMPLETE.json');F=[];D=[];rows=[];origins=[];skipped=[]
 for entry in inv['cases']:
  case=entry['case'];i=case['global_index'];chosen=None;source=None;kind=None;metric=None
  if i in new:
   d=read(new[i]['source']['path'])
   if d['high_quality_S0']:chosen=read(d['best']['path']);source=new[i]['source'];kind='fresh_IL_v1';metric='current_IL_actual_PDMS'
  else:
   candidates=[]
   for record in entry['existing_optimization_records']:
    if record['origin'].startswith('official_IL_v2') and record['prior_qualified']:
     d=read(record['source']['path']);cap=read(d['best']['path']);candidates.append((cap['selected']['conditional_ePDMS'],cap,record['source'],record['origin']))
   if candidates:_,chosen,source,kind=max(candidates,key=lambda r:r[0]);metric='source_IL_v2_ePDMS_not_rescored'
  if chosen is not None:
   artifact=chosen['selected_artifact'];z=np.load(artifact['path']);f=z['base_mean'].astype(np.float64);delta=z['effective_delta'].astype(np.float64);proof=dict(source=source,artifact=artifact,state_reuse='same officialIL Base and saved relative endpoint, no GT forward or scoring')
  elif i not in new and case['token'] in rl and rl[case['token']][0]['canonical_qualified_pair'] and any(r['origin']=='original_RL_v1' for r in entry['existing_optimization_records']):
   old,item=rl[case['token']];z=np.load(old['arrays']['path']);counts=z['token_counts_int64'].astype(np.float64);failed=(z['Base_pooled_float64']*counts[:,None]).sum(0)/counts.sum();teacher=(z['teacher_pooled_float64']*counts[:,None]).sum(0)/counts.sum();delta=teacher-failed;data=inputs.one(i);f=data['z'][data['mask']].mean(0).astype(np.float64);kind='reused_RL_v1_relative_delta';metric='source_RL_native_replay_PDMS_not_current_IL_validation';proof=dict(source=ref(item['path']),artifact=old['arrays'],state_reuse='saved RL paired difference anchored to cached IL Base mean; no oldGT replay/rescoring',cross_model=True)
  else:
   skipped.append(dict(index=i,token=case['token'],has_previous_optimization=bool(entry['existing_optimization_records']),reason='No source-qualified usable endpoint; preserve unsuccessful attempts, do not reoptimize'));continue
  assert f.shape==delta.shape==(384,) and np.isfinite(f).all() and np.isfinite(delta).all();F.append(f);D.append(delta);rows.append(dict(case,domain='REAL_REPLAY',identity='REAL|'+case['token']));origins.append(dict(index=i,origin=kind,qualification_metric=metric,qualified_on_current_IL_PDMS=kind=='fresh_IL_v1',current_IL_PDMS_quality_unknown=kind!='fresh_IL_v1',proof=proof))
 assert len(rows)>=64 and len({r['session'] for r in rows})>=8;f=np.array(F,np.float64);delta=np.array(D,np.float64);artifact=npz(FIT/'PAIRS.npz',base=f,teacher=f+delta,delta=delta,indices=np.array([r['global_index'] for r in rows]));atomic(FIT/'PAIRS.json',dict(status='READY_B13_IL_V1_SOURCE_LABELLED_REUSED_PAIRS',time=stamp(),pairs=len(rows),rows=rows,artifact=artifact,origins=origins,skipped=skipped,origin_counts={kind:sum(r['origin']==kind for r in origins) for kind in sorted({r['origin'] for r in origins})},only_current_IL_v1_TRAIN_failures=True,no_old_GT_reoptimization=True,no_old_GT_replay_or_rescoring=True,existing_qualified_source_not_claimed_current_IL_PDMS_verified=True,not_a_strict_metric_only_reoptimization_comparison=True,source_inventory=ref(BASE/'pairs/REUSE_INVENTORY.json'),new_cases=ref(BASE/'pairs/FRESH_ACCEPTANCE.json')),True);print('IL_V1_REUSED_PAIRS_COLLECTED',len(rows),flush=True)

def fit(a):
 check_code();import b13_il_experts_v2 as kernel
 kernel.FIT=FIT;kernel.fit(a)

def packed():
 check_code();folder=FIT/'launches';folder.mkdir(parents=True,exist_ok=True);children=[]
 for K in [7,8,9,10]:
  for fold in [-1,0,1,2,3,4]:
   log=(folder/f'K{K}_fold{fold}.log').open('x');child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'fit','--K',str(K),'--fold',str(fold)],stdout=log,stderr=subprocess.STDOUT);children.append((child,log,K,fold))
 errors=[]
 for child,log,K,fold in children:
  rc=child.wait();log.close()
  if rc:errors.append(dict(K=K,fold=fold,returncode=rc))
 assert not errors,errors;atomic(FIT/'COMPLETE.json',dict(status='FITTED_B13_IL_V1_K7_TO10_SIX_FOLD_PROPOSALS',time=stamp(),K_menu=[7,8,9,10],strength_menu=[1.,1.5,2.],source=ref(FIT/'PAIRS.json'),same_numeric_fitting_kernel_as_IL_v2=True,old_optimization_records_not_replayed_or_rescored=True),True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['collect','fit','packed']);p.add_argument('--K',type=int,default=8);p.add_argument('--fold',type=int,default=-1);a=p.parse_args();{'collect':collect,'fit':lambda:fit(a),'packed':packed}[a.action]()
