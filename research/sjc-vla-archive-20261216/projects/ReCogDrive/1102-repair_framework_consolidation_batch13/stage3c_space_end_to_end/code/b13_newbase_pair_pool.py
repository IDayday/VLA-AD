"""One backward worker per GPU; engineering gates precede synthetic-RL repair reconstruction."""
from b13_common import *
import argparse,concurrent.futures
S6=ROOT/'stage6_repair_after_synthetic_rl'
def pool(a):
 check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16;folder=S6/f'pairs/{a.scope}/pools/{a.pool:02d}';folder.mkdir(parents=True,exist_ok=True);children=[]
 for r,d in enumerate(devices):
  rank=a.pool*16+r;log=(folder/f'rank{rank:03d}.log').open('x');child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).parent/'b13_newbase_pairs.py'),'worker','--scope',a.scope,'--rank',str(rank),'--world',str(a.world)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=d),stdout=log,stderr=subprocess.STDOUT);children.append((child,log,rank))
 failed=[]
 for child,log,rank in children:
  rc=child.wait();log.close()
  if rc:failed.append(dict(rank=rank,returncode=rc))
 assert not failed,failed
 atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_NEW_BASE_PAIR_POOL',time=stamp(),scope=a.scope,pool=a.pool),True)
def gate():
 check_code();import numpy as np
 m=read(S6/'pairs/CASES.json');rows=[]
 for case in m['pilot_cases'][:16]:
  p=S6/'pairs/real16/cases'/case['token']/'COMPLETE.json';d=read(p);best=read(d['best']['path']);assert best['base_native_error']<2e-4 and len(best['gradients'])==4 and np.isfinite(best['gradients']).all();assert len(d['transfer'])==5;assert max(best['gradients'])>0;rows.append(ref(p))
 atomic(S6/'pairs/REAL16_GATE.json',dict(status='PASS_B13_NEW_BASE_GT_PAIR_REAL16',time=stamp(),scenes=len(rows),one_backward_process_per_GPU=True,cases=rows),True)
def collect():
 check_code();import numpy as np
 m=read(S6/'pairs/CASES.json');cases=m['cases'];qualified=[];base=[];delta=[];records=[]
 for c in cases:
  p=S6/'pairs/formal/cases'/c['token']/'COMPLETE.json';d=read(p);assert d['index']==c['global_index'];best=read(d['best']['path']);assert best['base_native_error']<2e-4 and best['steps']==24 and len(best['gradients'])==24 and np.isfinite(best['gradients']).all();records.append(dict(index=c['global_index'],qualified=d['high_quality_S0'],best_PDMS=best['selected_PDMS'],GT_reference_PDMS=best['feedback'][-1]['score']['score']*100,transfer_mean5=float(np.mean([r['score']['score']*100 for r in d['transfer']]))))
  if d['high_quality_S0']:
   z=np.load(best['selected_artifact']['path']);base.append(z['base_mean'].astype(np.float64));delta.append(z['effective_delta'].astype(np.float64));qualified.append(c)
 assert len(qualified)>=64 and len(set(c['session'] for c in qualified))>=8
 b=np.stack(base);d=np.stack(delta);artifact=npz(S6/'expert_fitting/PAIRS.npz',base=b,teacher=b+d,delta=d,indices=np.array([c['global_index'] for c in qualified]));atomic(S6/'expert_fitting/PAIRS.json',dict(status='READY_B13_CONTINUED_RL_OWN_TRAIN_PAIRS',time=stamp(),pairs=len(qualified),rows=qualified,artifact=artifact,source_model=ref(S6/'base/COMPLETE.json'),only_TRAIN=True,old_pairs_or_experts_reused=False),True)
 atomic(S6/'pairs/FULL_ACCEPTANCE.json',dict(status='PASS_B13_NEW_BASE_FULL_INITIAL_PAIRING',time=stamp(),scenes=len(cases),qualified=len(qualified),rows=records,fit_noise='S0',three_caps=[.005,.02,.1],fixed_five_noise_transfer=True,privileged_not_ordinary_result=True),True)
def fits():
 check_code();folder=S6/'expert_fitting/launch';folder.mkdir(parents=True,exist_ok=True);children=[]
 for fold in [-1,0,1,2,3,4]:
  log=(folder/f'fold{fold}.log').open('x');child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'fit_one','--fold',str(fold)],stdout=log,stderr=subprocess.STDOUT);children.append((child,log,fold))
 errors=[]
 for child,log,fold in children:
  rc=child.wait();log.close()
  if rc:errors.append(dict(fold=fold,returncode=rc))
 assert not errors,errors
 atomic(S6/'expert_fitting/PROPOSALS_COMPLETE.json',dict(status='FITTED_B13_NEW_BASE_SIX_FOLD_EXPERT_PROPOSALS',time=stamp(),K=8,rank=48,source_model=ref(S6/'base/COMPLETE.json'),not_behavior_accepted=True),True)
def fit_one(a):
 check_code();import b13_il_experts_v2 as mod
 mod.FIT=S6/'expert_fitting';mod.fit(argparse.Namespace(K=8,fold=a.fold))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['pool','gate','collect','fits','fit_one']);p.add_argument('--scope',default='formal');p.add_argument('--pool',type=int,default=0);p.add_argument('--world',type=int,default=96);p.add_argument('--fold',type=int,default=-1);a=p.parse_args();{'pool':lambda:pool(a),'gate':gate,'collect':collect,'fits':fits,'fit_one':lambda:fit_one(a)}[a.action]()
