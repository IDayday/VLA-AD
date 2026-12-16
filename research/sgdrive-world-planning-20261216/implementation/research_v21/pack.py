"""Align only observation-prefill activations to the existing training / evaluation order."""
from pathlib import Path
import torch,os,json,sys,fcntl,time,collections
from concurrent.futures import ProcessPoolExecutor
Z=Path(__file__).resolve().parent;D=Z.parent;R=D.parent/'qwen_drive_64_wta_20261128'
spec='alpamayo2edge_native2048_direct3cam4time_current8x8_history4x4_text16_v1'
source=R/'runtime/alpamayo2_edge_model'
def one(t,l,split):
 f=R/'data'/('alpamayo2_edge_'+split)/'prefix'/(t+'.pt')
 r=torch.load(f,map_location='cpu',weights_only=True)
 assert r['token']==t and r['log_name']==l and r['feature_spec']==spec and r['reasoning_mode']=='observation_prefill' and not r['explicit_reasoning_generated']
 assert r['backbone_checkpoint']==str(source) and r['prefix_mask'].all()
 assert r['camera_id'].tolist()==[j for j in range(3) for _ in range(112)]+[3]*16
 assert r['time_id'].tolist()==([0]*16+[1]*16+[2]*16+[3]*64)*3+[4]*16
 x=r['prefix'];assert x.shape==(352,2048) and x.dtype==torch.bfloat16 and x.isfinite().all()
 y=x[:336].reshape(3,112,2048)
 def pool(a,h):return a.float().reshape(-1,h,2,h,2,2048).mean((2,4)).flatten(1,2)
 q=torch.cat([pool(y[:,:48],2).reshape(3,12,2048),pool(y[:,48:],4)],1)
 return torch.cat([q.flatten(0,1),x[336:].float().view(4,4,2048).mean(1)]).bfloat16()
def block(a):
 s,i,rows=a;tok,logs=map(list,zip(*rows));f=Z/s/f'{i:06}.pt'
 if not f.exists():
  val=torch.stack([one(t,l,s) for t,l in rows])
  tmp=f.with_suffix('.tmp')
  torch.save(dict(start=i,tokens=tok,logs=logs,features=val),tmp);tmp.replace(f)
 u=torch.load(f,map_location='cpu',weights_only=True)
 assert u['tokens']==tok and u['logs']==logs and u['start']==i and u['features'].shape==(len(tok),88,2048) and u['features'].isfinite().all()
 return len(tok)
def main():
 torch.set_num_threads(1)
 if (Z/'packed.json').exists():return
 assert (source/'config.json').exists()
 data={'navtrain':[(x['token'],x['log_name']) for x in map(json.loads,open(D/'research_v2/train.jsonl'))]}
 import numpy as np
 with np.load(D/'research_v19/paired.npz') as r:data['navtest']=list(zip(r['tokens'].tolist(),r['logs'].tolist()))
 tr,te=data.values()
 assert len(set(t for t,l in tr))==len(tr)==103288 and len(set(t for t,l in te))==len(te)==12146
 for j in [0,1]:assert not set(r[j] for r in tr)&set(r[j] for r in te)
 now=time.time();report=dict(start=now,cmd=sys.argv,pid=os.getpid(),workers=32,spec=spec,model=str(source),inputs=['prefix'],layout='3 cameras x (3 history at 2x2 + current 4x4) + 4 text groups; non-overlapping mean in fp32 to bf16',source=str(R/'data'))
 def save(name):
  report.update(seconds=time.time()-now);p=Z/(name+'.json');q=p.with_suffix('.tmp');q.write_text(json.dumps(report,indent=2));q.replace(p)
 with ProcessPoolExecutor(32) as pool:
  for s,m in data.items():
   stride=16 if s=='navtrain' else 8
   b=[(s,i,m[i:i+stride]) for i in range(0,len(m),stride)]
   report[s]=0
   for j in range(0,len(b),192):
    report[s]+=sum(pool.map(block,b[j:j+192]));save('progress');print(s,report[s],round(time.time()-now,1),flush=True)
   assert report[s]==len(m)
 save('packed')
if __name__=='__main__':
 with (Z/'pack.lock').open('a') as f:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);main()
