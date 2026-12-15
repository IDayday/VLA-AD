"""Rebuild same-scene counterfactual pairs on real and actually-exposed synthetic TRAIN."""
from b13_common import *
from b13_mixed_base import BASE
import argparse,concurrent.futures,multiprocessing

def prepare():
 environment('mixed_pair_manifest');check_code();import numpy as np
 from b13_native_inputs import synthetic_folder
 from b13_syn_rl_input import metric
 meta=read(BASE/'DATA.json');behavior=read(BASE/'base/behavior/COMPLETE.json');values=np.load(behavior['components_path'],mmap_mode='r');cases=[];counts={}
 for i in meta['indices']['TRAIN_ALL']:
  score=float(values[i,0,0]*100)
  if score>=70:continue
  row=dict(meta['rows'][i],baseline_PDMS_S0=score)
  if row['domain']=='SYNTHETIC':row['token']=read(synthetic_folder(row)/'COMPLETE.json')['identity']['token'];row['metric_cache']=metric(row)
  old='/mnt/sjc_workspace/ReCogDrive/'
  if row['metric_cache'].startswith(old):row['metric_cache']=str(W/row['metric_cache'][len(old):])
  cases.append(row);counts[row['domain']]=counts.get(row['domain'],0)+1
 np.random.default_rng(2026111334).shuffle(cases);assert cases and set(c['global_index'] for c in cases)<=set(meta['indices']['TRAIN_ALL']);atomic(BASE/'pairs/CASES.json',dict(status='READY_B13_EXPANDED_REAL_SYN_FAILURE_PAIRS',time=stamp(),scenes=len(cases),cases=cases,domain_counts=counts,caps=[.005,.02,.1],steps=24,criterion='new Base actual S0<70; optimized actual S0>90; same per-domain declared evaluator and same thresholds',only_TRAIN_ALL=True,source=ref(BASE/'base/behavior/COMPLETE.json'),old_Base_pairs_not_implicitly_reused=True,real_and_synthetic_same_optimizer_budget=True),True);print('EXPANDED_GT_PAIR_MANIFEST',counts,flush=True)

class Model:
 def __init__(self):
  import numpy as np
  from b13_mixed_base import head
  from b13_il_library import Inputs
  self.head=head();self.inputs=Inputs(BASE/'input_cache/COMPLETE.json');self.cfg=read(B1/'configs/repair_final_baseline.json');self.behavior=read(BASE/'base/behavior/COMPLETE.json');self.plans=np.load(self.behavior['trajectory_path'],mmap_mode='r');self.versions={k:p._version for k,p in self.head.named_parameters()}
 def prepare(self,case):
  import torch,numpy as np,gzip,pickle
  from b13_native_inputs import synthetic_folder
  row=self.inputs.one(case['global_index']);self.z=torch.tensor(row['z'],device='cuda')[None];self.mask=torch.tensor(row['mask'],device='cuda');self.aux=torch.tensor(row['aux'],device='cuda')[None]
  if case['domain']=='SYNTHETIC':
   source=read(synthetic_folder(case)/'COMPLETE.json')['small'];target=np.load(source['path'])['GT'];origin=dict(source=source,domain='SYNTHETIC')
  else:
   feature=case['feature_dir'];old='/mnt/sjc_workspace/ReCogDrive/'
   if feature.startswith(old):feature=str(W/feature[len(old):])
   path=Path(feature)/'trajectory_target.gz';target=retry(lambda:pickle.loads(gzip.decompress(path.read_bytes()))['trajectory']);origin=dict(source=ref(path),domain='REAL_REPLAY')
  self.target=torch.tensor(target,device='cuda',dtype=torch.float32);assert self.target.shape==(8,3) and torch.isfinite(self.target).all()
  with torch.no_grad():native=self.predict(None,case['token'],0)
  error=float(np.max(abs(native.cpu().numpy()-self.plans[case['global_index'],0])));assert error<2e-4;return dict(native=native,native_error=error,feature=origin)
 def predict(self,z,token,n=0):
  from b10_driver_teacher import sample_chain
  return sample_chain(self.head,self.z if z is None else z,self.aux,token,noise=n)[1]
 def edit(self,delta,cap):
  from r2_counterfactual import edited_value
  class View:
   prefix={'interface_post':self.z}
   def mask(_,block,group):return self.mask,True
  return edited_value(View(),'interface_post','valid_mean',delta,cap)
 def verify(self):
  for k,p in self.head.named_parameters():assert not p.requires_grad and p._version==self.versions[k],k

def worker(a):
 environment(f'mixed_GT_pairs/{a.scope}/{a.rank}');check_code();import torch
 import b13_newbase_pairs as optimization
 from b13_mixed_feedback import score,score_init
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;optimization.S6=BASE;manifest=read(BASE/'pairs/CASES.json');cases=manifest['cases']
 if a.scope in ['DSW','real16']:
  number=1 if a.scope=='DSW' else 8;cases=[c for c in cases if c['domain']=='REAL_REPLAY'][:number]+[c for c in cases if c['domain']=='SYNTHETIC'][:number]
 cases=cases[a.rank::a.world];model=Model();begin=time.monotonic()
 with concurrent.futures.ProcessPoolExecutor(1,mp_context=multiprocessing.get_context('spawn'),initializer=score_init) as scoring:
  for j,case in enumerate(cases):
   dest=BASE/f'pairs/{a.scope}/cases/{case["global_index"]:06d}';optimization.optimize(model,case,scoring,dest,steps=4 if a.scope in ['DSW','real16'] else 24,score_function=score);atomic(BASE/f'pairs/{a.scope}/workers/{a.rank:03d}/LIVE.json',dict(time=stamp(),done=j+1,total=len(cases),seconds=time.monotonic()-begin))
 atomic(BASE/f'pairs/{a.scope}/workers/{a.rank:03d}/COMPLETE.json',dict(status='COMPLETE_B13_EXPANDED_NEW_BASE_PAIR_RANK',time=stamp(),scope=a.scope,scenes=len(cases)),True)

def pool(a):
 check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16;folder=BASE/f'pairs/{a.scope}/pools/{a.pool:02d}';folder.mkdir(parents=True,exist_ok=True);children=[]
 for j,device in enumerate(devices):
  rank=a.pool*16+j;log=(folder/f'rank{rank:03d}.log').open('x');child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--scope',a.scope,'--rank',str(rank),'--world',str(a.world)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=device),stdout=log,stderr=subprocess.STDOUT);children.append((child,log,rank))
 errors=[]
 for child,log,rank in children:
  rc=child.wait();log.close()
  if rc:errors.append(dict(rank=rank,returncode=rc))
 assert not errors,errors;atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_EXPANDED_NEW_BASE_PAIR_POOL',time=stamp(),scope=a.scope,pool=a.pool),True)

def audit(a):
 check_code();import numpy as np
 manifest=read(BASE/'pairs/CASES.json');cases=manifest['cases']
 if a.scope in ['DSW','real16']:
  number=1 if a.scope=='DSW' else 8;cases=[c for c in cases if c['domain']=='REAL_REPLAY'][:number]+[c for c in cases if c['domain']=='SYNTHETIC'][:number]
 report=[]
 for case in cases:
  folder=BASE/f'pairs/{a.scope}/cases/{case["global_index"]:06d}';d=read(folder/'COMPLETE.json');assert d['index']==case['global_index'] and len(d['transfer'])==5;assert d['source']==ref(BASE/'base/COMPLETE.json')
  for cap in manifest['caps']:
   c=read(folder/f'cap{cap:g}/COMPLETE.json');assert c['relative_edit']<=cap+1e-7 and c['base_native_error']<2e-4 and len(c['gradients'])==(4 if a.scope in ['DSW','real16'] else 24) and np.isfinite(c['gradients']).all();assert c['selected_PDMS']>=case['baseline_PDMS_S0']-1e-8
  report.append(dict(index=case['global_index'],identity=case['identity'],domain=case['domain'],qualified=d['high_quality_S0'],source=ref(folder/'COMPLETE.json')))
 status={'DSW':'PASS_B13_EXPANDED_NEW_BASE_PAIRS_DSW','real16':'PASS_B13_EXPANDED_NEW_BASE_PAIRS_REAL16','formal':'PASS_B13_EXPANDED_NEW_BASE_FULL_PAIRS'}[a.scope];atomic(BASE/f'pairs/{a.scope}_ACCEPTANCE.json',dict(status=status,time=stamp(),scenes=len(report),rows=report,domain_counts={domain:dict(attempted=sum(r['domain']==domain for r in report),qualified=sum(r['domain']==domain and r['qualified'] for r in report)) for domain in ['REAL_REPLAY','SYNTHETIC']},same_budget_and_thresholds=True,not_deployable_performance=True),True);print('EXPANDED_PAIR_AUDIT',a.scope,len(report),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','worker','pool','audit']);p.add_argument('--scope',default='formal');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=64);p.add_argument('--pool',type=int,default=0);a=p.parse_args();{'prepare':prepare,'worker':lambda:worker(a),'pool':lambda:pool(a),'audit':lambda:audit(a)}[a.action]()
