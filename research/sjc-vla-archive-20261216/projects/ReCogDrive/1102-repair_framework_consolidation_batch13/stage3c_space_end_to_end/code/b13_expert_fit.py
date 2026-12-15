"""TRAIN-only D48/full-direction clusters; proposals require separate behaviour acceptance."""
from b13_common import *
import argparse,pickle
LIB=W/'1024-representation_distillation_diagnosis_batch5/stage2/offline_library/code'
def modules():
 sys.path.insert(0,str(LIB))
 import ol_l1_geometry_v1 as geo,ol_l1_operators_v1 as ops
 return geo,ops
def collect():
 import numpy as np
 manifest=read(RUN/'pairs/CASES.json');rows=[];base=[];teacher=[];deltas=[];sources=[]
 for case in manifest['cases']:
  p=RUN/'pairs/cases'/case['token']/'COMPLETE.json'
  if not p.exists():raise RuntimeError('Full pairing incomplete: '+case['token'])
  done=read(p)
  if not done['high_quality_S0']:continue
  cap=read(done['best']['path']);artifact=cap['selected_artifact'];assert sha(artifact['path'])==artifact['sha256'];z=np.load(artifact['path']);base.append(z['base_mean'].astype(np.float64));d=z['effective_delta'].astype(np.float64);deltas.append(d);teacher.append(z['base_mean'].astype(np.float64)+d);rows.append(case);sources.append(ref(p))
 assert len(rows)>=64 and len(set(r['session'] for r in rows))>=8,'Insufficient qualified pairs; do not silently lower D48/K8'
 artifact=npz(RUN/'expert_fitting/PAIRS.npz',base=np.asarray(base),teacher=np.asarray(teacher),delta=np.asarray(deltas),indices=np.asarray([r['global_index'] for r in rows],np.int64))
 atomic(RUN/'expert_fitting/PAIRS.json',dict(status='READY_B13_IL_PAIRED_FIT_DATA',time=stamp(),pairs=len(rows),rows=rows,artifact=artifact,sources=sources,only_TRAIN=True,qualification='actual conditional S0 ePDMS>90 and positive population marginal; transfer not used to select'),True)
def fit(a):
 environment('expert_fit/'+str(a.fold),'v2');check_code();import numpy as np,torch
 torch.set_num_threads(1);geo,ops=modules();pack=read(RUN/'expert_fitting/PAIRS.json');z=np.load(pack['artifact']['path']);rows=pack['rows'];sessions=sorted(set(r['session'] for r in rows));rng=np.random.default_rng(20261113);rng.shuffle(sessions);folds={s:i%5 for i,s in enumerate(sessions)};take=np.array([i for i,r in enumerate(rows) if a.fold<0 or folds[r['session']]!=a.fold]);held=np.array([i for i,r in enumerate(rows) if a.fold>=0 and folds[r['session']]==a.fold]);f=z['base'][take];s=z['teacher'][take];d=z['delta'][take];rms=np.sqrt(np.square(d).mean(1));space=geo.fit_space(f,s,rms,'D','valid_shared384',48);assert space['status']=='VALID_SPACE',space['status'];B=space['basis'];view=dict(view='valid_shared384');g=geo.geometry(B,view,np.full(len(take),.5,np.float64),d,rms);identity=hashlib.sha256((pack['artifact']['sha256']+'|'+str(a.fold)).encode()).hexdigest();cl=geo.cluster(g,'C_to_P',8,[rows[i]['token'] for i in take],[rows[i]['session'] for i in take],identity);assert cl['status']=='VALID_DIRECTION_CLUSTER';D0=float(np.median(rms));experts=[];projections_f=f@B;projections_s=s@B
 for k in range(8):
  ix=np.flatnonzero(cl['labels']==k);assert len(ix)>0;F=projections_f[ix];S=projections_s[ix];mean=(S-F).mean(0);dataset=ops.paired_rows(F,S);session=ops.MLPTrainingSession(dataset,D0,20261113+k,'cpu');curve=[]
  for step in range(2000):
   value=session.step()
   if step%200==0:curve.append({key:v for key,v in value.items() if key!='batch_indices'})
  experts.append(dict(cluster=k,mean=mean,MLP=session.snapshot(),qualified_indices=take[ix],sessions=sorted(set(rows[take[j]]['session'] for j in ix)),curve=curve))
 payload=dict(basis=B,center=space['center'],space=space,cluster=cl,D0=D0,base_cap_RMS=2*D0,experts=experts,fit_indices=take,held_indices=held,folds=folds,view=view)
 out=RUN/f'expert_fitting/fold{a.fold}';out.mkdir(parents=True,exist_ok=True);path=out/'PROPOSALS.pkl';assert not path.exists();tmp=path.with_suffix('.tmp');tmp.write_bytes(pickle.dumps(payload,protocol=pickle.HIGHEST_PROTOCOL));os.link(tmp,path);tmp.unlink()
 atomic(out/'COMPLETE.json',dict(status='FITTED_B13_IL_EXPERT_PROPOSALS_NOT_BEHAVIOR_ACCEPTED',time=stamp(),fold=a.fold,fit_pairs=len(take),held_pairs=len(held),space_rank=48,K=8,order='C_to_P',methods=['mean','mlp'],alpha=1.,base_cap_RMS=2*D0,artifact=ref(path),source=ref(RUN/'expert_fitting/PAIRS.json'),math_sources=[ref(LIB/'ol_l1_geometry_v1.py'),ref(LIB/'ol_l1_operators_v1.py')],ordinary_evaluation_not_yet_run=True),True)
 print('B13_EXPERT_PROPOSALS_FIT',a.fold,len(take),flush=True)
def selftest():
 environment('expert_math_selftest','v2');import numpy as np
 geo,_=modules();rng=np.random.default_rng(13);f=rng.normal(size=(128,384));d=rng.normal(size=(128,384))*.02;s=f+d;rms=np.sqrt(np.square(d).mean(1));space=geo.fit_space(f,s,rms,'D','valid_shared384',48);B=space['basis'];assert np.linalg.norm(B.T@B-np.eye(48))<1e-8
 # The array-only legacy kernel must equal direct SVD subspace projection.
 _,_,vt=np.linalg.svd(d/rms[:,None],full_matrices=False);error=float(np.max(abs(B@B.T-vt[:48].T@vt[:48])));assert error<1e-10
 atomic(RUN/'engineering/EXPERT_MATH_GATE.json',dict(status='PASS_B13_EXPERT_SVD_KERNEL',time=stamp(),projector_error=error,synthetic_math_only=True,no_real_fit=True),True);print('B13_EXPERT_MATH_PASS',error,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['collect','fit','selftest']);p.add_argument('--fold',type=int,default=-1);a=p.parse_args();{'collect':collect,'fit':lambda:fit(a),'selftest':selftest}[a.action]()
