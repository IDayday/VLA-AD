"""Matched front-end end-to-end controls. Fitting never reads TUNE/TEST feedback."""
from b13_common import *
import argparse,pickle
BASE=ROOT/'stage3c_space_end_to_end'
SEEDS=[2026111301,2026111302,2026111303]
PROGRAM=W/'1024-representation_distillation_diagnosis_batch5/stage2/offline_library/full_six_evaluation/preparation/v2/programs/D_C8_original.json'

def load_tree(manifest):
 import numpy as np
 d=read(manifest);assert sha(d['arrays']['path'])==d['arrays']['sha256'];arrays=np.load(d['arrays']['path'])
 def decode(node):
  if node['kind']=='scalar':return node['value']
  if node['kind']=='ndarray':return arrays[node['member']].copy()
  if node['kind']=='dict':return {decode(k):decode(v) for k,v in node['items']}
  if node['kind'] in ['list','tuple']:return [decode(v) for v in node['items']]
  raise ValueError(node['kind'])
 return decode(d['tree'])

def prepare():
 check_code();import numpy as np
 parent=W/'1024-representation_distillation_diagnosis_batch5/stage2/offline_library/preparation/stage_a_final_factory_v1/ALLTRAIN_PLAN.json';plan=read(parent);pack=read(plan['pair_pack']['path']);wanted=set(plan['Q_indices']);rows=[];f=[];s=[];actual_rms=[];proofs=[]
 for item in pack['cases']:
  record=read(item['path'])
  if record['index'] not in wanted:continue
  assert record['canonical_qualified_pair'];z=np.load(record['arrays']['path']);counts=z['token_counts_int64'].astype(np.float64);f.append((z['Base_pooled_float64']*counts[:,None]).sum(0)/counts.sum());s.append((z['teacher_pooled_float64']*counts[:,None]).sum(0)/counts.sum());actual_rms.append(float(z['actual_fulltoken_teacher_RMS_float64']));rows.append(dict(global_index=record['index'],token=record['token'],session=record['session']));proofs.append(ref(item['path']))
 assert len(rows)==1807 and len({r['session'] for r in rows})>=8;sessions=sorted({r['session'] for r in rows});np.random.default_rng(20261113).shuffle(sessions);folds={s:i%5 for i,s in enumerate(sessions)};artifact=npz(BASE/'PAIRS.npz',base=np.array(f,np.float64),teacher=np.array(s,np.float64),source_fulltoken_RMS=np.array(actual_rms,np.float64),indices=np.array([r['global_index'] for r in rows]));atomic(BASE/'PAIRS.json',dict(status='READY_B13_FRONT_END_MATCHED_PAIRS',time=stamp(),rows=rows,pairs=len(rows),sessions=len(sessions),folds=folds,artifact=artifact,sources=proofs,source=ref(parent),correct_pair_source_identical_for_E1_E2=True,not_ordinary_performance=True),True)
 libraries=[dict(name='E1_DIRECTION_MATCHED',group='E1',library_seed=0)]+[dict(name=f'{group}_S{seed}',group=group,library_seed=seed) for group in ['E2_RANDOM_GROUPS','E3_SHUFFLED_PAIRS','E4_RANDOM_D48'] for seed in SEEDS]+[dict(name='R6_FIXED_NATIVE_CLUSTERS',group='R6',library_seed=0)];atomic(BASE/'LIBRARIES.json',dict(status='PLANNED_B13_FRONT_END_END_TO_END_LIBRARIES',time=stamp(),libraries=libraries,formal_compute_requires_IL_v2_complete=True,method_menu=['centroid_D0','mlp'],MLP_steps_per_cluster=2000,training_seeds_for_E1_R6=[20261026,20261027,20261028],first_seed_for_random_banks=20261026,additional_repeats_condition='key comparison: seed sensitivity, near tie, reversed Oracle/deployable ordering or central paper conclusion',E4_primary_comparison='R6 exact originalD48 all-fixed native-cluster centroids',E1_may_differ_from_native_main_library=True),True);print('FRONT_END_SOURCE_PREPARED',len(rows),len(libraries),flush=True)

def shuffled_assignment(sessions,rng):
 import numpy as np
 sessions=np.asarray(sessions);groups=[np.flatnonzero(sessions==s) for s in sorted(set(sessions))];rng.shuffle(groups)
 for group in groups:rng.shuffle(group)
 order=np.concatenate(groups);largest=max(map(len,groups));assert largest*2<=len(order),'cross-session one-to-one assignment impossible';shift=int(rng.integers(largest,len(order)-largest+1));permutation=np.empty(len(order),np.int64);permutation[order]=np.roll(order,shift);assert np.all(sessions!=sessions[permutation]) and len(set(permutation))==len(order);return permutation

def fit(a):
 environment('frontend_fit/'+a.library+'/'+str(a.fold),'v2');check_code();import numpy as np,torch
 assert (RUN/'workflow/FINAL_ACCEPTANCE.json').exists() and (RUN/'navhard_transfer/ACCEPTANCE.json').exists(),'Formal front-end fitting waits for current IL/v2 completion; source preparation is independent.'
 torch.set_num_threads(1);from b13_expert_fit import modules
 geo,ops=modules();manifest=read(BASE/'LIBRARIES.json');spec=next(r for r in manifest['libraries'] if r['name']==a.library);assert spec['group'] in ['E1','E2_RANDOM_GROUPS','E3_SHUFFLED_PAIRS'];pack=read(BASE/'PAIRS.json');arrays=np.load(pack['artifact']['path']);rows=pack['rows'];take=np.array([i for i,r in enumerate(rows) if a.fold<0 or pack['folds'][r['session']]!=a.fold]);held=np.array([i for i,r in enumerate(rows) if a.fold>=0 and pack['folds'][r['session']]==a.fold]);F=arrays['base'][take];S=arrays['teacher'][take];correct_delta=S-F;paired_D0=float(np.median(np.sqrt(np.square(correct_delta).mean(1))));sessions=[rows[i]['session'] for i in take];tokens=[rows[i]['token'] for i in take];permutation=np.arange(len(take));rng=np.random.default_rng(spec['library_seed']+100*(a.fold+1))
 if spec['group']=='E3_SHUFFLED_PAIRS':permutation=shuffled_assignment(sessions,rng);S=S[permutation]
 delta=S-F;rms=np.sqrt(np.square(delta).mean(1));space=geo.fit_space(F,S,rms,'D','valid_shared384',48);assert space['status']=='VALID_SPACE';B=space['basis'];geometry=geo.geometry(B,dict(view='valid_shared384'),np.full(len(take),.5,np.float64),delta,rms);cluster=geo.cluster(geometry,'C_to_P',8,tokens,sessions,'B13_FRONT_END_MATCHED_CLUSTER|'+str(a.fold));assert cluster['status']=='VALID_DIRECTION_CLUSTER';labels=cluster['labels'].copy();anchor_counts=np.bincount(labels,minlength=8)
 if spec['group']=='E2_RANDOM_GROUPS':labels=np.repeat(np.arange(8),anchor_counts);rng.shuffle(labels);assert np.array_equal(np.bincount(labels,minlength=8),anchor_counts)
 experts=[]
 for k in range(8):
  ix=np.flatnonzero(labels==k);assert len(ix)>0;f=F[ix]@B;s=S[ix]@B;d=s-f;unit=d/np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-12);center=unit.mean(0);centroid=center/max(float(np.linalg.norm(center)),1e-12)*paired_D0*np.sqrt(384.);training=ops.MLPTrainingSession(ops.paired_rows(f,s),paired_D0,20261113+k,'cpu');curve=[]
  for step in range(2000):
   loss=training.step()
   if step%200==0:curve.append({key:value for key,value in loss.items() if key!='batch_indices'})
  experts.append(dict(cluster=k,centroid_D0=centroid,MLP=training.snapshot(),fit_source_indices=take[ix],teacher_source_indices=take[permutation[ix]],sessions=sorted({sessions[j] for j in ix}),curve=curve))
 held_sessions={rows[i]['session'] for i in held};assert not held_sessions.intersection(sessions) and not held_sessions.intersection(rows[take[i]]['session'] for i in permutation)
 payload=dict(basis=B,center=space['center'],space=space,cluster=dict(cluster,labels=labels),D0=paired_D0,experts=experts,fit_indices=take,held_indices=held,permutation=permutation,folds=pack['folds'],view=dict(view='valid_shared384'));out=BASE/'libraries'/a.library/f'fold{a.fold}';out.mkdir(parents=True,exist_ok=True);p=out/'PROPOSALS.pkl'
 with p.open('xb') as stream:pickle.dump(payload,stream,protocol=pickle.HIGHEST_PROTOCOL)
 atomic(out/'COMPLETE.json',dict(status='FITTED_B13_FRONT_END_CONTROL_PROPOSALS',time=stamp(),library=spec,fold=a.fold,artifact=ref(p),source=ref(BASE/'PAIRS.json'),fit_pairs=len(take),held_pairs=len(held),rank=48,K=8,menu=['centroid_D0','mlp'],steps_per_MLP=2000,anchor_counts=anchor_counts.tolist(),group_counts=np.bincount(labels,minlength=8).tolist(),all_teacher_sources_within_fit_sessions=True,pairing_normalization='pooled paired-delta RMS in all three matched branches; original fulltoken RMS retained as source metadata',D0='correct-pair training-fold reference, fixed across E1/E2/E3',ordinary_and_operator_selection_pending=True),True);print('FRONT_END_FIT_COMPLETE',a.library,a.fold,flush=True)

def fixed_native():
 environment('frontend_native_fixed_directions','v2');check_code();import numpy as np
 from b13_expert_fit import modules
 geo,_=modules();program=read(PROGRAM);bank=read(program['bank']['path']);decoder=read(bank['space']['path'])['decoder'];assert sha(decoder['path'])==decoder['sha256'];z=np.load(decoder['path']);B=z['basis_float64'];D0=float(z['D0_float64']);vectors=[np.zeros(384,np.float32)];records=[]
 for slot in sorted(bank['selected_slots'],key=lambda r:r['old_slot']):
  common=load_tree(slot['common']['path']);q=common['centroid_coefficients'];requested=geo.request(q,B,dict(view='valid_shared384'),D0,2.,2.)['requested_shifts_float64'][0,0];rms=np.sqrt(np.square(requested).mean());effective=requested*min(1.,2*D0/max(float(rms),1e-20));vectors.append((effective*1.5).astype(np.float32));records.append(dict(candidate=slot['old_slot']+1,new_cluster=slot['new_cluster'],old_method=slot['selection']['method'],new_method='centroid_D0',common=slot['common'],changed=slot['selection']['method']!='centroid_D0'))
 vectors=np.stack(vectors);assert [r['candidate'] for r in records if r['changed']]==[3,7];old=np.load(W/'1027-route_information_diagnosis_batch7/stage3/cache/states_v1/DELTAS384.npy',mmap_mode='r');unchanged=[r['candidate'] for r in records if not r['changed']];error=float(np.max(abs(vectors[unchanged]-np.array(old[:128,unchanged])*np.float32(1.5))));assert error<2e-6
 payloads=[dict(name='R6_FIXED_NATIVE_CLUSTERS',basis=B,fixed=vectors,source=ref(PROGRAM),records=records)]
 for seed in SEEDS:
  rng=np.random.default_rng(seed);q=rng.normal(size=(8,48));q/=np.linalg.norm(q,axis=1,keepdims=True);directions=q@B.T;amplitudes=np.linalg.norm(vectors[1:].astype(np.float64),axis=1);values=np.r_[np.zeros((1,384)),directions*amplitudes[:,None]].astype(np.float32);assert np.max(abs(np.linalg.norm(values[1:].astype(np.float64),axis=1)-amplitudes))<1e-6;assert np.max(abs(values[1:]-values[1:]@B@B.T))<1e-6;payloads.append(dict(name=f'E4_RANDOM_D48_S{seed}',basis=B,fixed=values,source=ref(PROGRAM),seed=seed,reference='R6_FIXED_NATIVE_CLUSTERS',random_after_subspace_not_random384=True))
 out=BASE/'fixed_native';out.mkdir(parents=True,exist_ok=True);p=out/'BANKS.pkl'
 with p.open('xb') as stream:pickle.dump(payloads,stream,protocol=pickle.HIGHEST_PROTOCOL)
 atomic(out/'COMPLETE.json',dict(status='READY_B13_EXACT_R6_AND_RANDOM_IN_NATIVE_D48',time=stamp(),banks=ref(p),source_program=ref(PROGRAM),changed_original_candidates=[3,7],unchanged_candidates=unchanged,maximum_centroid_reconstruction_error=error,unchanged_runtime_uses_original_delta_bytes=True,match_per_expert_actual_RMS=True,rank=48,K=8,lambda_fixed=1.5,D0=D0,R6_all_fixed_reference_for_E4=True,not_ordinary_result=True),True);print('EXACT_R6_RANDOM_D48_PREPARED',error,flush=True)

from b13_space_e2e import fit

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','fit','fixed_native']);p.add_argument('--library');p.add_argument('--fold',type=int,default=-1);a=p.parse_args();{'prepare':prepare,'fit':lambda:fit(a),'fixed_native':fixed_native}[a.action]()
