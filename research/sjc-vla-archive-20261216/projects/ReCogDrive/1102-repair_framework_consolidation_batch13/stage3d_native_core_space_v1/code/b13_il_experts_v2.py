"""TRAIN-only D48/full-direction clusters; proposals require separate behaviour acceptance."""
from b13_common import *
import argparse,pickle
FIT=RUN/'expert_fitting/v2'
LIB=W/'1024-representation_distillation_diagnosis_batch5/stage2/offline_library/code'
def modules():
 sys.path.insert(0,str(LIB))
 import ol_l1_geometry_v1 as geo,ol_l1_operators_v1 as ops
 return geo,ops
def collect():
 import numpy as np
 manifest=read(RUN/'pairs/CASES.json');rows=[];base=[];teacher=[];deltas=[];sources=[];added=0
 assert read(ROOT/'stage1_workflow/WORKFLOW_SPEC.json')['status']=='FROZEN_B13_REPRODUCIBLE_MAIN_WORKFLOW'
 for case in manifest['cases']:
  p=RUN/'pairs/cases'/case['token']/'COMPLETE.json';done=read(p)
  if not done['high_quality_S0']:
   q=RUN/'pair_strengthening/A64_WARM/cases'/case['token']/'COMPLETE.json'
   if q.exists() and read(q)['high_quality_S0']:p=q;done=read(q);added+=1
  if not done['high_quality_S0']:continue
  cap=read(done['best']['path']);assert cap['selected']['conditional_ePDMS']>90 and cap['selected']['population_marginal_scaled']>0;artifact=cap['selected_artifact'];assert sha(artifact['path'])==artifact['sha256'];z=np.load(artifact['path']);f=z['base_mean'].astype(np.float64);d=z['effective_delta'].astype(np.float64);base.append(f);teacher.append(f+d);deltas.append(d);rows.append(case);sources.append(ref(p))
 assert len(rows)==2386 and added==17
 artifact=npz(FIT/'PAIRS.npz',base=np.asarray(base),teacher=np.asarray(teacher),delta=np.asarray(deltas),indices=np.asarray([r['global_index'] for r in rows],np.int64))
 atomic(FIT/'PAIRS.json',dict(status='READY_B13_IL_PAIRED_FIT_DATA',time=stamp(),pairs=len(rows),rows=rows,artifact=artifact,sources=sources,only_TRAIN=True,qualification='S0 failure and actual conditional high-quality endpoint; initial2369 + A64new17',extra_mean5_cohort_not_fitted=True,workflow=ref(ROOT/'stage1_workflow/WORKFLOW_SPEC.json')),True)
def fit(a):
 environment('expert_fit/'+str(a.fold),'v2');check_code();import numpy as np,torch
 K=getattr(a,'K',8);destination=(FIT if K==8 else FIT/f'K{K}')/f'fold{a.fold}/COMPLETE.json'
 if destination.exists():
  existing=read(destination);assert existing['K']==K and existing['source']==ref(FIT/'PAIRS.json');return
 torch.set_num_threads(1);geo,ops=modules();assert set(geo.K_MENU)<=set(range(1,11));geo.K_MENU=tuple(range(1,11));pack=read(FIT/'PAIRS.json');z=np.load(pack['artifact']['path']);rows=pack['rows'];sessions=sorted(set(r['session'] for r in rows));rng=np.random.default_rng(20261113);rng.shuffle(sessions);folds={s:i%5 for i,s in enumerate(sessions)};take=np.array([i for i,r in enumerate(rows) if a.fold<0 or folds[r['session']]!=a.fold]);held=np.array([i for i,r in enumerate(rows) if a.fold>=0 and folds[r['session']]==a.fold]);f=z['base'][take];s=z['teacher'][take];d=z['delta'][take];rms=np.sqrt(np.square(d).mean(1));space=geo.fit_space(f,s,rms,'D','valid_shared384',48);assert space['status']=='VALID_SPACE',space['status'];B=space['basis'];view=dict(view='valid_shared384');g=geo.geometry(B,view,np.full(len(take),.5,np.float64),d,rms);identity=hashlib.sha256((pack['artifact']['sha256']+'|'+str(a.fold)).encode()).hexdigest();K=getattr(a,'K',8);cl=geo.cluster(g,'C_to_P',K,[rows[i]['token'] for i in take],[rows[i]['session'] for i in take],identity);assert cl['status']=='VALID_DIRECTION_CLUSTER';D0=float(np.median(rms));experts=[];projections_f=f@B;projections_s=s@B
 for k in range(K):
  ix=np.flatnonzero(cl['labels']==k);assert len(ix)>0;F=projections_f[ix];S=projections_s[ix];mean=(S-F).mean(0);dd=S-F;unit=dd/np.maximum(np.linalg.norm(dd,axis=1,keepdims=True),1e-12);center=unit.mean(0);centroid=center/max(float(np.linalg.norm(center)),1e-12)*D0*np.sqrt(384.);dataset=ops.paired_rows(F,S);session=ops.MLPTrainingSession(dataset,D0,20261113+k,'cpu');curve=[]
  for step in range(2000):
   value=session.step()
   if step%200==0:curve.append({key:v for key,v in value.items() if key!='batch_indices'})
  experts.append(dict(cluster=k,mean=mean,centroid_D0=centroid,MLP=session.snapshot(),qualified_indices=take[ix],sessions=sorted(set(rows[take[j]]['session'] for j in ix)),curve=curve))
 payload=dict(basis=B,center=space['center'],space=space,cluster=cl,D0=D0,base_cap_RMS=2*D0,experts=experts,fit_indices=take,held_indices=held,folds=folds,view=view)
 out=(FIT if K==8 else FIT/f'K{K}')/f'fold{a.fold}';out.mkdir(parents=True,exist_ok=True);path=out/'PROPOSALS.pkl';assert not path.exists();tmp=path.with_suffix('.tmp');tmp.write_bytes(pickle.dumps(payload,protocol=pickle.HIGHEST_PROTOCOL));os.link(tmp,path);tmp.unlink()
 atomic(out/'COMPLETE.json',dict(status='FITTED_B13_IL_EXPERT_PROPOSALS_NOT_BEHAVIOR_ACCEPTED',time=stamp(),fold=a.fold,fit_pairs=len(take),held_pairs=len(held),space_rank=48,K=K,order='C_to_P',methods=['mean','centroid_D0','mlp'],alpha=1.,base_cap_RMS=2*D0,artifact=ref(path),source=ref(FIT/'PAIRS.json'),math_sources=[ref(LIB/'ol_l1_geometry_v1.py'),ref(LIB/'ol_l1_operators_v1.py')],ordinary_evaluation_not_yet_run=True),True)
 print('B13_EXPERT_PROPOSALS_FIT',a.fold,len(take),flush=True)
def selftest():
 environment('expert_math_selftest','v2');import numpy as np
 geo,_=modules();rng=np.random.default_rng(13);f=rng.normal(size=(128,384));d=rng.normal(size=(128,384))*.02;s=f+d;rms=np.sqrt(np.square(d).mean(1));space=geo.fit_space(f,s,rms,'D','valid_shared384',48);B=space['basis'];assert np.linalg.norm(B.T@B-np.eye(48))<1e-8
 # The array-only legacy kernel must equal direct SVD subspace projection.
 _,_,vt=np.linalg.svd(d/rms[:,None],full_matrices=False);error=float(np.max(abs(B@B.T-vt[:48].T@vt[:48])));assert error<1e-10
 atomic(RUN/'engineering/EXPERT_MATH_GATE.json',dict(status='PASS_B13_EXPERT_SVD_KERNEL',time=stamp(),projector_error=error,synthetic_math_only=True,no_real_fit=True),True);print('B13_EXPERT_MATH_PASS',error,flush=True)
def packed():
 check_code();root=FIT/'launch';root.mkdir(parents=True,exist_ok=True);children=[]
 for fold in [-1,0,1,2,3,4]:
  log=(root/f'fold{fold}.log').open('x');p=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'fit','--fold',str(fold)],stdout=log,stderr=subprocess.STDOUT);children.append((p,log,fold))
 errors=[]
 for p,log,fold in children:
  rc=p.wait();log.close()
  if rc:errors.append(dict(fold=fold,returncode=rc))
 assert not errors,errors
 atomic(FIT/'PROPOSALS_COMPLETE.json',dict(status='FITTED_B13_IL_V2_SIX_FOLDS_NOT_BEHAVIOR_ACCEPTED',time=stamp(),folds=[ref(FIT/f'fold{k}/COMPLETE.json') for k in [-1,0,1,2,3,4]],workflow=ref(ROOT/'stage1_workflow/WORKFLOW_SPEC.json'),no_TUNE_or_TEST_fitting=True),True)
def menu_packed():
 check_code();out=FIT/'K7_10_menu_recovery_r023';out.mkdir(parents=True,exist_ok=True);children=[]
 for K in [7,9,10]:
  for fold in [-1,0,1,2,3,4]:
   log=(out/f'K{K}_fold{fold}.log').open('x');p=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'fit','--K',str(K),'--fold',str(fold)],stdout=log,stderr=subprocess.STDOUT);children.append((p,log,K,fold))
 errors=[]
 for p,log,K,fold in children:
  rc=p.wait();log.close()
  if rc:errors.append(dict(K=K,fold=fold,returncode=rc))
 assert not errors,errors
 rows=[]
 for K in [7,8,9,10]:
  for fold in [-1,0,1,2,3,4]:rows.append(dict(K=K,fold=fold,proposal=ref((FIT if K==8 else FIT/f'K{K}')/f'fold{fold}/COMPLETE.json')))
 atomic(FIT/'K7_10_MENU_COMPLETE.json',dict(status='FITTED_B13_IL_K7_8_9_10_SIX_FOLD_PROPOSALS',time=stamp(),rows=rows,K8_reused=True,strength_menu=[1.,1.5,2.],not_behavior_accepted=True,private_K_menu_extension='1..10 inthis process only; original geometry math and20restarts unchanged; no shared source edits'),True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['collect','fit','selftest','packed','menu_packed']);p.add_argument('--fold',type=int,default=-1);p.add_argument('--K',type=int,default=8);a=p.parse_args();{'collect':collect,'fit':lambda:fit(a),'selftest':selftest,'packed':packed,'menu_packed':menu_packed}[a.action]()
