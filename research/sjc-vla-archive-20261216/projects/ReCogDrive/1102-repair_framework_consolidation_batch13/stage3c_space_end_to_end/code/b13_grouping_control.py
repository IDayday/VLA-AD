"""R4/R5: balanced random grouping, projection order and one global repair; same paired D48."""
from b13_common import *
import argparse,pickle
BASE=ROOT/'stage3_ablations/GROUPING_CONTROL';ANCHOR=ROOT/'stage3_ablations/PAIRING_CONTROL'
def prepare():
 environment('S3_grouping_fit','v2');check_code();import numpy as np
 from b13_expert_fit import modules
 geo,_=modules();source=read(ANCHOR/'READY.json');original=pickle.loads(Path(source['banks']['path']).read_bytes())[0];B=original['basis'];D0=source['D0'];parent=read(source['source']['path']);pack=read(parent['pair_pack']['path']);wanted=set(parent['Q_indices']);rows=[];delta=[]
 for refcase in pack['cases']:
  c=read(refcase['path'])
  if c['index'] not in wanted:continue
  z=np.load(c['arrays']['path']);counts=z['token_counts_int64'].astype(np.float64);delta.append((z['teacher_pooled_float64']*counts[:,None]).sum(0)/counts.sum()-(z['Base_pooled_float64']*counts[:,None]).sum(0)/counts.sum());rows.append(dict(token=c['token'],session=c['session'],index=c['index']))
 d=np.stack(delta);assert len(d)==1807;rms=np.sqrt(np.square(d).mean(1));assert abs(float(np.median(rms))-D0)<1e-9;labels=original['cluster']['labels'];counts=np.bincount(labels,minlength=8);payload=[dict(original,name='PAIRED_ANCHOR')];report=[dict(name='PAIRED_ANCHOR',unique_experts=8,cluster_pairs=counts.tolist(),same_as_R1_anchor=True)]
 def shifts(labels,k):
  out=[np.zeros(384,np.float32)]
  for j in range(k):
   dd=d[labels==j]@B;dd/=np.maximum(np.linalg.norm(dd,axis=1,keepdims=True),1e-12);center=dd.mean(0);center/=max(float(np.linalg.norm(center)),1e-12);v=center@B.T;v=v/max(float(np.linalg.norm(v)),1e-12)*D0*np.sqrt(384.)*3.;out.append(v.astype(np.float32))
  if k==1:out=out[:1]+[out[1].copy() for _ in range(8)]
  return np.stack(out)
 for r in range(3):
  random=np.repeat(np.arange(8),counts);np.random.default_rng(2026111341+r).shuffle(random);assert np.array_equal(np.bincount(random,minlength=8),counts);supports=[len(set(rows[i]['session'] for i in np.flatnonzero(random==j))) for j in range(8)];assert min(supports)>=4;payload.append(dict(name=f'RANDOM{r}',shifts=shifts(random,8),labels=random));report.append(dict(name=f'RANDOM{r}',unique_experts=8,seed=2026111341+r,cluster_pairs=counts.tolist(),cluster_sessions=supports,labels_independent_of_hidden_and_scores=True))
 g=geo.geometry(B,dict(view='valid_shared384'),np.full(len(d),.5,np.float64),d,rms);cl=geo.cluster(g,'P_to_C',8,[r['token'] for r in rows],[r['session'] for r in rows],'B13_R1_FIXED_CLUSTER_INITIALIZATION');assert cl['status']=='VALID_DIRECTION_CLUSTER';payload.append(dict(name='P_TO_C',shifts=shifts(cl['labels'],8),cluster=cl));report.append(dict(name='P_TO_C',unique_experts=8,cluster_pairs=np.bincount(cl['labels'],minlength=8).tolist(),same_D48=True,only_clustering_order_changed=True))
 global_labels=np.zeros(len(d),np.int64);payload.append(dict(name='GLOBAL_K1',shifts=shifts(global_labels,1),labels=global_labels));report.append(dict(name='GLOBAL_K1',unique_experts=1,duplicate_slots_are_not_independent_options=True,physical_RMS=3*D0))
 p=BASE/'BANKS.pkl';p.parent.mkdir(parents=True,exist_ok=True);assert not p.exists();p.write_bytes(pickle.dumps(payload,protocol=pickle.HIGHEST_PROTOCOL));atomic(BASE/'READY.json',dict(status='READY_B13_GROUPING_AND_ORDER_CONTROLS',time=stamp(),banks=ref(p),source=ref(ANCHOR/'READY.json'),pairs=len(d),rows=report,D0=D0,rank=48,only_TRAIN_fit=True,centroid_only_anchor=True,all_actual_edit_RMS=3*D0,anchor_reuse_root=str(ANCHOR),normal_router_not_involved=True),True)
def accept():
 check_code();import numpy as np
 manifest=read(BASE/'READY.json');meta=read(W/'1028-drivor_trajectory_selection_batch8/stage2/manifests/DATA.json');result=[]
 for pop in ['TUNE','TEST']:
  ids=meta['indices'][pop];scores=np.stack([np.load(read(BASE/f'formal/cases/{i:06d}/COMPLETE.json')['arrays']['path'])['components'][...,0] for i in ids])*100
  for j,arm in enumerate(manifest['rows']):
   values=scores[:,j].mean(2);base=values[:,0];best=values.max(1);result.append(dict(name=arm['name'],unique_experts=arm['unique_experts'],population=pop,scenes=len(ids),Base_PDMS=float(base.mean()),Oracle_PDMS=float(best.mean()),Oracle_delta=float((best-base).mean()),forced_mean_expert_delta=float((values[:,1:].mean(1)-base).mean()),fixed_scene_choice_S0_S4=True))
 atomic(BASE/'ACCEPTANCE.json',dict(status='PASS_B13_GROUPING_ORDER_FULL_BEHAVIOR_CONTROLS',time=stamp(),source=ref(BASE/'READY.json'),reused_anchor=ref(ANCHOR/'ACCEPTANCE.json'),rows=result,not_ordinary_router_or_small_library_latency=True,three_balanced_random_group_seeds=True,PtoC_same_K_space_budget_recipe=True,does_not_claim_all_operator_families_compared=True),True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','accept']);a=p.parse_args();prepare() if a.action=='prepare' else accept()
