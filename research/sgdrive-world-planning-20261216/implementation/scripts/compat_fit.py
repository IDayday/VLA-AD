"""Two matched transition models. No benchmark scores, future states or past labels at inference."""
import os,sys,json,math,time
from pathlib import Path
import numpy as np
import torch,torch.nn as nn,torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from concurrent.futures import ThreadPoolExecutor
D=Path(__file__).resolve().parents[1];Z=D/'research_v26'
CFG=dict(variants=['blind','history'],seed=42,epochs=24,batch=256,lr=.0003,weight_decay=.01,train_size=85216,training_roster=103288,arms_per_pair=72,optimizer='AdamW',loss='mean unweighted binary cross entropy',clip=1.,steps=333*24)
def save(p,q):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(q,indent=2));t.replace(p)
def vector(p,e):
 # x,y,yaw + displacement + changes in displacement, and measured initial velocity and acceleration
 a=torch.diff(p,dim=-2,prepend=torch.zeros_like(p[...,:1,:]))
 a=torch.cat([a[...,:2],torch.atan2(a[...,2:].sin(),a[...,2:].cos())],-1)
 b=torch.diff(a,dim=-2)
 return torch.cat([(p/p.new_tensor([40,12,1])).flatten(-2),(a/a.new_tensor([5,2,.3])).flatten(-2),(b/b.new_tensor([1,1,.1])).flatten(-2),(e/e.new_tensor([10,3,4,4]))[:,None,None].expand(-1,2,6,-1)],-1)
class Both(nn.Module):
 def __init__(self):
  super().__init__()
  import copy
  head=nn.Sequential(nn.Linear(219,256),nn.LayerNorm(256),nn.SiLU(),nn.Linear(256,256),nn.LayerNorm(256),nn.SiLU(),nn.Linear(256,128),nn.SiLU(),nn.Linear(128,1))
  self.nets=nn.ModuleList([head,copy.deepcopy(head)])
 def forward(self,x,p):
  old=p[:,:,:,None].expand(-1,-1,-1,6,-1);current=x[:,:,None].expand(-1,-1,6,-1,-1)
  null=torch.zeros_like(old)
  return torch.stack([net(torch.cat([current,k,current-k],-1)).squeeze(-1).float() for k,net in zip([null,old],self.nets)],1)
def train(rank):
 assert not (Z/'heads.pt').exists()
 r=json.load(open(Z/'targets.json'));assert r['valid_pairs']==85216 and r['scenes']==103288
 start=time.monotonic()
 def load(i):
  with np.load(Z/'labels'/f'{i:06}.npz') as d:return tuple(d[k] for k in ['tokens','plans','initial','valid','compat'])
 with ThreadPoolExecutor(3) as pool:tokens,x,e,valid,y=[np.concatenate(a) for a in zip(*pool.map(load,range(0,103288,256)))]
 t=np.load(D/'research_v6/source.npz')
 assert np.array_equal(t['tokens'],tokens) and len(set(tokens))==103288
 ix=np.flatnonzero(valid);assert np.array_equal(t['prev'][ix],ix-1)
 x=vector(torch.as_tensor(x,device='cuda').float().reshape(-1,2,6,8,3),torch.as_tensor(e,device='cuda').float())
 y=torch.as_tensor(y,device='cuda').float()
 assert x.shape==(103288,2,6,73) and x.isfinite().all()
 torch.manual_seed(42);m=DDP(Both().cuda(),device_ids=[rank],static_graph=True,gradient_as_bucket_view=True)
 opt=torch.optim.AdamW(m.parameters(),lr=CFG['lr'],weight_decay=.01,fused=True)
 sch=torch.optim.lr_scheduler.OneCycleLR(opt,CFG['lr'],total_steps=CFG['steps'],pct_start=.05,cycle_momentum=False)
 rng=np.random.default_rng(42);curves=[]
 for epoch in range(24):
  order=rng.permutation(ix);n=len(order)
  assert n==85216 and len(np.unique(order))==n and valid[order].all()
  ids=torch.as_tensor(np.pad(order,(0,256*333-n),mode='edge').reshape(-1,8,32)[:,rank],device='cuda')
  avg=torch.zeros(2,device='cuda')
  for step,k in enumerate(ids):
   opt.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=torch.bfloat16):out=m(x[k],x[k-1])
   t=y[k,None].expand_as(out)
   losses=F.binary_cross_entropy_with_logits(out,t,reduction='none').mean((2,3,4))
   used=min(256,n-step*256);active=max(0,min(32,used-32*rank))
   pieces=losses[:active].sum(0)
   (pieces.sum()*(8./used)).backward()
   for net in m.module.nets:nn.utils.clip_grad_norm_(net.parameters(),1.)
   opt.step();sch.step();avg+=pieces.detach()
  dist.all_reduce(avg);assert avg.isfinite().all()
  if rank==0:
   curves.append(dict(step=(epoch+1)*333,bce=(avg/n).tolist(),seconds=time.monotonic()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20))
   print(curves[-1],flush=True)
 if rank==0:
  torch.save(dict(config=CFG,state=m.module.state_dict()),Z/'heads.tmp');(Z/'heads.tmp').replace(Z/'heads.pt')
  save(Z/'fit_receipt.json',dict(config=CFG,targets=r,curves=curves,elapsed=time.monotonic()-start,draws=n*24,logits_supervised_per_arm=n*24*72))
 dist.barrier()
 return m.module.eval()
@torch.inference_mode()
def emit(rank,m):
 # Observed status from the SGDrive input cache. No simulator states.
 z=np.load(D/'navtest_v2_causal/causal.npz')
 tokens=z['tokens'];j=z['prev'];p=z['plans']
 assert len(tokens)==12146
 def status(i):
  f=torch.load(D/'navtest/features'/f'{i:05}.pt',map_location='cpu',weights_only=True)
  assert f['tokens']==tokens[i:i+8].tolist()
  return f['features']['status_feature'][:,4:8].float()
 with ThreadPoolExecutor(3) as pool:e=torch.cat(list(pool.map(status,range(0,12146,8)))).cuda()
 x=vector(torch.tensor(p,device='cuda').reshape(-1,2,6,8,3),e)
 ids=np.flatnonzero(j>=0)[rank::8];vals=[]
 for i in range(0,len(ids),128):
  a=ids[i:i+128];vals.append(m(x[a],x[j[a]]).sigmoid().cpu().numpy())
 with (Z/'pred'/f'{rank}.npz').open('wb') as f:np.savez(f,ids=ids,tokens=tokens[ids],probs=np.concatenate(vals))
def merge():
 z=np.load(D/'navtest_v2_causal/causal.npz');t=z['tokens'];prev=z['prev'];assert len(t)==12146
 prob=np.zeros((len(t),2,2,6,6),np.float32);seen=np.zeros(len(t),bool)
 for rank in range(8):
  with np.load(Z/'pred'/f'{rank}.npz') as d:
   i=d['ids'];assert np.array_equal(d['tokens'],t[i]) and not seen[i].any();seen[i]=True;prob[i]=d['probs']
 assert seen.sum()==10040 and np.array_equal(seen,prev>=0) and np.isfinite(prob).all()
 assert np.max(np.ptp(prob[:,0],axis=2))<1e-5
 with (Z/'predicted.tmp').open('wb') as f:np.savez_compressed(f,tokens=t,probs=prob)
 (Z/'predicted.tmp').replace(Z/'predicted.npz')
 save(Z/'predicted.json',dict(checkpoint=str(Z/'heads.pt'),scenes=len(t),valid_pairs=int(seen.sum()),variants=CFG['variants']))
if __name__=='__main__':
 if 'merge' in sys.argv:merge()
 else:
  rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);assert int(os.environ['WORLD_SIZE'])==8
  torch.backends.cuda.matmul.allow_tf32=False;dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
  emit(rank,train(rank));dist.destroy_process_group()
