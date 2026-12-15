"""Joint real/synthetic paired D48, eight direction clusters and matched centroid/MLP menu."""
from b13_common import *
from b13_mixed_base import BASE
import argparse,pickle
FIT=BASE/'expert_fitting'

def collect():
 check_code();import numpy as np
 manifest=read(BASE/'pairs/CASES.json');acceptance=read(BASE/'pairs/formal_ACCEPTANCE.json');assert acceptance['scenes']==len(manifest['cases']);rows=[];f=[];s=[];sources=[]
 for case in manifest['cases']:
  folder=BASE/f'pairs/formal/cases/{case["global_index"]:06d}';d=read(folder/'COMPLETE.json')
  if not d['high_quality_S0']:continue
  cap=read(d['best']['path']);assert cap['selected_PDMS']>90;z=np.load(cap['selected_artifact']['path']);base=z['base_mean'].astype(np.float64);delta=z['effective_delta'].astype(np.float64);f.append(base);s.append(base+delta);rows.append(case);sources.append(ref(folder/'COMPLETE.json'))
 assert len(rows)>=64 and len({r['session'] for r in rows})>=8;artifact=npz(FIT/'PAIRS.npz',base=np.array(f),teacher=np.array(s),indices=np.array([r['global_index'] for r in rows]));sessions=sorted({r['session'] for r in rows});np.random.default_rng(20261113).shuffle(sessions);folds={s:i%5 for i,s in enumerate(sessions)};atomic(FIT/'PAIRS.json',dict(status='READY_B13_MIXED_TRAIN_QUALIFIED_PAIRS',time=stamp(),pairs=len(rows),rows=rows,artifact=artifact,folds=folds,sources=sources,domain_counts={domain:sum(r['domain']==domain for r in rows) for domain in ['REAL_REPLAY','SYNTHETIC']},same_threshold_actual_S0_above90=True,real_official_and_synthetic_observed_proxy_distinguished=True,all_source_sessions_excluded_from_held_fit=True),True);print('MIXED_QUALIFIED_PAIRS',len(rows),flush=True)

def fit(a):
 environment('mixed_expert_fit/'+str(a.fold),'v2');check_code();import numpy as np,torch
 from b13_expert_fit import modules
 torch.set_num_threads(1);geo,ops=modules();pack=read(FIT/'PAIRS.json');arrays=np.load(pack['artifact']['path']);rows=pack['rows'];take=np.array([i for i,r in enumerate(rows) if a.fold<0 or pack['folds'][r['session']]!=a.fold]);held=np.array([i for i,r in enumerate(rows) if a.fold>=0 and pack['folds'][r['session']]==a.fold]);F=arrays['base'][take];S=arrays['teacher'][take];delta=S-F;rms=np.sqrt(np.square(delta).mean(1));space=geo.fit_space(F,S,rms,'D','valid_shared384',48);assert space['status']=='VALID_SPACE';basis=space['basis'];geometry=geo.geometry(basis,dict(view='valid_shared384'),np.full(len(take),.5,np.float64),delta,rms);cluster=geo.cluster(geometry,'C_to_P',8,[rows[i]['identity'] for i in take],[rows[i]['session'] for i in take],'B13_MIXED_K8|'+str(a.fold));assert cluster['status']=='VALID_DIRECTION_CLUSTER';D0=float(np.median(rms));experts=[]
 for k in range(8):
  ix=np.flatnonzero(cluster['labels']==k);assert len(ix)>0;f=F[ix]@basis;s=S[ix]@basis;d=s-f;unit=d/np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-12);center=unit.mean(0);centroid=center/max(float(np.linalg.norm(center)),1e-12)*D0*np.sqrt(384.);training=ops.MLPTrainingSession(ops.paired_rows(f,s),D0,20261113+k,'cpu');curve=[]
  for step in range(2000):
   loss=training.step()
   if step%200==0:curve.append({key:value for key,value in loss.items() if key!='batch_indices'})
  experts.append(dict(cluster=k,centroid_D0=centroid,MLP=training.snapshot(),fit_indices=take[ix],domain_counts={domain:sum(rows[take[j]]['domain']==domain for j in ix) for domain in ['REAL_REPLAY','SYNTHETIC']},sessions=sorted({rows[take[j]]['session'] for j in ix}),curve=curve))
 out=FIT/f'fold{a.fold}';out.mkdir(parents=True,exist_ok=True);p=out/'PROPOSALS.pkl';payload=dict(basis=basis,center=space['center'],space=space,cluster=cluster,D0=D0,experts=experts,fit_indices=take,held_indices=held,folds=pack['folds'],view=dict(view='valid_shared384'))
 with p.open('xb') as stream:pickle.dump(payload,stream,protocol=pickle.HIGHEST_PROTOCOL)
 atomic(out/'COMPLETE.json',dict(status='FITTED_B13_MIXED_NEW_BASE_EXPERT_PROPOSALS',time=stamp(),fold=a.fold,fit_pairs=len(take),held_pairs=len(held),rank=48,K=8,order='C_to_P',methods=['centroid_D0','mlp'],steps_per_MLP=2000,artifact=ref(p),source=ref(FIT/'PAIRS.json'),only_expanded_TRAIN=True,ordinary_behavior_pending=True),True)

def packed():
 check_code();root=FIT/'launches';root.mkdir(parents=True,exist_ok=True);children=[]
 for fold in [-1,0,1,2,3,4]:
  log=(root/f'fold{fold}.log').open('x');child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'fit','--fold',str(fold)],stdout=log,stderr=subprocess.STDOUT);children.append((child,log,fold))
 errors=[]
 for child,log,fold in children:
  rc=child.wait();log.close()
  if rc:errors.append(dict(fold=fold,returncode=rc))
 assert not errors,errors;atomic(FIT/'COMPLETE.json',dict(status='FITTED_B13_MIXED_NEW_BASE_ALL_FOLDS',time=stamp(),folds=[ref(FIT/f'fold{fold}/COMPLETE.json') for fold in [-1,0,1,2,3,4]],no_TEST_or_TUNE_fit=True),True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['collect','fit','packed']);p.add_argument('--fold',type=int,default=-1);a=p.parse_args();{'collect':collect,'fit':lambda:fit(a),'packed':packed}[a.action]()
