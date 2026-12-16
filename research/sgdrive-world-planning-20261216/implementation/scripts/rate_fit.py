"""GPU-only endpoint-conditioned execution residual. No Navtest calls during fitting."""
import torch,torch.nn as nn,torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import copy,os,sys,time,json,numpy as np
from pathlib import Path
D=Path(__file__).resolve().parents[1];Z=D/'research_v36';N=103288
cfg=dict(seed=42,variants=['slope','rate','rate_pair'],lr=.0003,epochs=24,steps=9696,global_batch=256,optimizer='fused AdamW',weight_decay=.01,clip=1.,train_size=N,valid_pairs=85216,padding='zero weight',K=6,loss=['travel allocation and smoothness','same intent adjacent intervals'],inputs='frozen V15, V25, V26; measured ego')
def save(path,o):
 t=path.with_suffix('.tmp');t.write_text(json.dumps(o,allow_nan=False,indent=2));t.replace(path)
def wrap(x):return torch.atan2(torch.sin(x),torch.cos(x))
def motion(p):
 z=torch.cat([torch.zeros_like(p[...,:1,:]),p],-2)
 d=z[...,1:,:]-z[...,:-1,:]
 a=z[...,:-1,2];c=a.cos();s=a.sin()
 return torch.stack([d[...,0]*c+d[...,1]*s,d[...,1]*c-d[...,0]*s,wrap(d[...,2])],dim=-1)
from curve_fit import inputs,huber
class Schedule(nn.Module):
 def __init__(self):
  super().__init__()
  self.mlp=nn.Sequential(nn.Linear(100,256),nn.LayerNorm(256),nn.SiLU(),nn.Linear(256,256),nn.LayerNorm(256),nn.SiLU(),nn.Linear(256,128),nn.SiLU(),nn.Linear(128,4))
  nn.init.zeros_(self.mlp[-1].weight);nn.init.zeros_(self.mlp[-1].bias)
  t=torch.arange(8)/7
  self.register_buffer('basis',torch.stack([(1-t)**3,3*t*(1-t)**2,3*t*t*(1-t),t**3],-1))
 def forward(self,x):return self.mlp(x).float()
def length(p):
 return torch.linalg.vector_norm(torch.diff(p[...,:2],dim=-2,prepend=torch.zeros_like(p[...,:1,:2])),dim=-1)
def schedule(p):
 d=length(p);avg=d.mean(-1,keepdim=True)
 u=torch.arange(8,device=d.device)-3.5
 m=((d*u).sum(-1,keepdim=True)/42).clamp(-avg/3.5,avg/3.5)
 return (avg+m*u).clamp_min(0.)
class Trio(nn.Module):
 def __init__(self):
  super().__init__();a=Schedule();self.nets=nn.ModuleList([a,copy.deepcopy(a),copy.deepcopy(a)])
 def forward(self,x,q):
  c=torch.stack([m(x) for m in self.nets])
  with torch.autocast('cuda',enabled=False):
   avg=q.mean(-1,keepdim=True)
   j=torch.arange(8,device=q.device)-3.5
   m=(q[...,7:]-avg)+avg*c[0,...,:1].tanh()
   a=avg+j*m.clamp(-avg,avg)/3.5
   r=q*(c[1:].tanh()@self.nets[1].basis.T).exp()
   r=r*(avg/r.mean(-1,keepdim=True).clamp_min(1.e-10))
   return torch.cat([a.unsqueeze(0),r],dim=0).clamp_min(0.)
def objectives(z,q,gt,dg,valid):
 d=dg.sum(-1,keepdim=True)
 target=torch.where(d>1.e-4,dg*q.sum(-1,keepdim=True)/d.clamp_min(1.e-4),q)
 err=z[:,1]-target[1]
 base=(huber(err/.45)+.25*huber((z[:,1]-q[1])/.45)).mean((-1,-2))+huber(torch.diff(err)/.15).mean((-1,-2))
 u=z[2,1,:,:,:-1]-z[2,0,:,:,1:]
 loss=huber(u/.45).mean((-1,-2))+huber(torch.diff(u)/.15).mean((-1,-2))
 return base+torch.stack([torch.zeros_like(loss),torch.zeros_like(loss),loss])*valid
def train(rank):
 assert not (Z/'heads.pt').exists()
 tic=time.monotonic()
 with np.load(D/'research_v33/train.npz') as d:
  assert len(set(d['tokens']))==N
  bank,e,m,g=[torch.as_tensor(d[k],device='cuda') for k in ('p','e','m','g')]
 assert int(m.sum())==85216 and not bool(m[0])
 p,q=bank.split(6,dim=1);x=inputs(p,q,e);gt=g[:,None];dg=length(gt);q=schedule(p)
 assert x.shape==(N,6,100) and x.isfinite().all()
 torch.manual_seed(42)
 net=DDP(Trio().cuda(),device_ids=[rank],static_graph=True,gradient_as_bucket_view=True)
 opt=torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=.01,fused=True)
 sched=torch.optim.lr_scheduler.OneCycleLR(opt,cfg['lr'],total_steps=cfg['steps'],pct_start=.05,cycle_momentum=False)
 rand=np.random.default_rng(42);curves=[]
 for epoch in range(24):
  order=rand.permutation(N);assert len(np.unique(order))==N
  ids=torch.as_tensor(np.pad(order,(0,404*256-N),mode='edge').reshape(404,8,32)[:,rank],device='cuda')
  avg=torch.zeros(3,device='cuda')
  for step,k in enumerate(ids):
   opt.zero_grad(set_to_none=True)
   ij=torch.stack([k-m[k].long(),k]);v=q[ij]
   with torch.autocast('cuda',dtype=torch.bfloat16):z=net(x[ij],v)
   if epoch==step==0:
    assert torch.allclose(z[0],z[2],rtol=0,atol=2.e-6) and torch.allclose(z[0],v,rtol=0,atol=2.e-6)
    assert z.min()>=0 and torch.allclose(z.sum(-1),v[None].sum(-1),atol=1.e-5)
   loss=objectives(z,v,gt[ij],dg[ij],m[k])
   used=min(256,N-step*256);active=max(0,min(32,used-rank*32));assert loss.shape==(3,32)
   part=loss[:,:active].sum(1);(part.sum()*(8./used)).backward()
   for sub in net.module.nets:nn.utils.clip_grad_norm_(sub.parameters(),1.)
   opt.step();sched.step();avg+=part.detach()
  dist.all_reduce(avg);assert avg.isfinite().all()
  if not rank:
   curves.append(dict(step=(epoch+1)*404,loss=(avg/N).tolist(),seconds=time.monotonic()-tic,peak_mib=torch.cuda.max_memory_allocated()/2**20))
   print(curves[-1],flush=True)
 if not rank:
  torch.save(dict(config=cfg,state=net.module.state_dict()),Z/'heads.tmp');(Z/'heads.tmp').replace(Z/'heads.pt')
  save(Z/'fit_receipt.json',dict(config=cfg,curves=curves,draws=N*24,elapsed=time.monotonic()-tic,matched_intervals=85216*7*24))
 dist.barrier()
 return net.module.eval()
@torch.inference_mode()
def emit(rank,net):
 with np.load(D/'research_v32/plans.npz') as r,np.load(D/'research_v28/student.npz') as a:
  assert np.array_equal(r['tokens'],a['tokens']) and a['arms'][-1]=='learned_smooth'
  ids=np.arange(rank,12146,8)
  p=torch.as_tensor(r['raw'][ids,None],device='cuda');e=torch.as_tensor(r['initial'][ids],device='cuda')
  q=torch.as_tensor(a['poses'][ids,-1,None],device='cuda')
  v=schedule(p)
  d=net(inputs(p,q,e),v)[:,:,0].transpose(0,1)
  assert d.min()>=0 and torch.allclose(d.sum(-1),v.sum(-1),atol=1.e-5)
  y=d
  assert y.shape==(len(p),3,8) and y.isfinite().all()
  with (Z/f'part{rank}.npz').open('wb') as f:np.savez(f,indices=ids,tokens=r['tokens'][ids],poses=y.cpu().numpy())
def merge():
 with np.load(D/'research_v32/plans.npz') as d:t,l,q=d['tokens'],d['logs'],d['raw']
 y=np.full((12146,3,8),np.nan,dtype='f')
 for r in range(8):
  with np.load(Z/f'part{r}.npz') as a:
   i=a['indices'];assert np.array_equal(t[i],a['tokens']) and np.isnan(y[i]).all()
   y[i]=a['poses']
 assert np.isfinite(y).all() and y.min()>=0
 sys.path.insert(0,str(Z))
 from interpolate import positions
 lengths=y;y=positions(q,lengths)
 assert (y[:,:,-1]==q[:,None,-1]).all()
 with (Z/'plans.tmp').open('wb') as f:np.savez_compressed(f,tokens=t,logs=l,poses=y,lengths=lengths,arms=cfg['variants'])
 (Z/'plans.tmp').replace(Z/'plans.npz')
 save(Z/'sealed.json',dict(n=len(y),arms=cfg['variants'],weight=str(Z/'heads.pt'),utc=time.time()))
if __name__=='__main__':
 if 'merge' in sys.argv:merge()
 else:
  rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);assert int(os.environ['WORLD_SIZE'])==8
  torch.backends.cuda.matmul.allow_tf32=False;dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
  emit(rank,train(rank));dist.destroy_process_group()
