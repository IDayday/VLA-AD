"""Offline missing CEMx2 candidate trajectories, native batch1; all old assets stay read-only."""
from nv2_common import *
import argparse
def worker(a):
 from nv2_raw_inference import environment
 environment('oracle_cem2/'+a.population+'/'+a.scope+'/'+str(a.rank));check_code();sys.path.insert(0,str(B12/'frozen_code/r057'))
 # Reuse only the already-verified frozen head and ordinary interface input reader.
 from b12_counterfactual_search import Runner
 from nv2_oracle_common import cem_delta
 import numpy as np,torch
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;assert torch.cuda.device_count()==1;r=Runner();meta=read(ROOT/'resources/DATA.json');ids=np.sort(meta['indices'][a.population])[a.rank::a.world];ids=ids[:a.limit] if a.limit else ids;out=ROOT/'oracle/generator_workers'/a.population/a.scope/f'rank{a.rank:03d}';out.mkdir(parents=True,exist_ok=True);done=[];begin=time.monotonic()
 if (out/'COMPLETE.json').exists():return
 baseline=np.load(B8/'cache/candidates/D_C8_original/TRAJECTORIES.npy',mmap_mode='r')
 for index in ids:
  i=int(index);folder=ROOT/'oracle/cem_double_trajectories'/a.population/f'case{i:06d}';receipt=folder/'COMPLETE.json'
  if receipt.exists():done.append(read(receipt));continue
  delta=2*cem_delta(np.array(r.delta[i]));e=r.inputs(i);plans=[np.array(baseline[i,0])]
  # Original native per-candidate batch size is preserved for all new outputs.
  for k in range(1,9):plans.append(r.generate(i,e,delta[k:k+1],range(5))[0])
  plans=np.array(plans);assert plans.shape==(9,5,8,3) and np.isfinite(plans).all();folder.mkdir(parents=True,exist_ok=True);path=folder/'TRAJECTORIES.npz';tmp=path.with_suffix('.tmp')
  with tmp.open('wb') as f:np.savez(f,trajectories=plans,delta=delta)
  os.replace(tmp,path);d=dict(status='COMPLETE_NV2_CEM_DOUBLE_NATIVE_TRAJECTORIES',time=stamp(),index=i,population=a.population,artifact=ref(path),native_candidate_batch=1,original_G_frozen=True);atomic(receipt,d,True);done.append(d);atomic(out/'LIVE.json',dict(time=stamp(),done=len(done),total=len(ids),seconds=time.monotonic()-begin))
 atomic(out/'COMPLETE.json',dict(status='COMPLETE_NV2_ORACLE_GENERATOR_RANK',time=stamp(),population=a.population,rank=a.rank,world=a.world,scenes=len(done),indices=[d['index'] for d in done],engineering_only=bool(a.limit)),True);print('CEM_DOUBLE_OFFLINE_DONE',a.population,a.rank,len(done),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--population',default='TEST',choices=['TEST','TRAIN','TUNE']);p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=96);p.add_argument('--scope',default='formal');p.add_argument('--limit',type=int,default=0);worker(p.parse_args())
