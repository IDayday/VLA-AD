from union_fit import load_all,read_check
from matched_fit import *
from control_search import judge,utility
Z=D/'research_v15'
NAMES=['imitate','reward']
class Refiner(Judge):
 def __init__(self):
  super().__init__()
  self.query=nn.Parameter(torch.randn(1,5,128)*.02)
  self.readout[-1]=nn.Linear(128,12)
  nn.init.zeros_(self.readout[-1].bias)
  nn.init.zeros_(self.readout[-1].weight)
  t=torch.arange(1,9).float()/8
  self.register_buffer('basis',torch.stack([4*t**2*(1-t)**2,4*t**3*(1-t),t**4,t**2*(1-t)**3*10],1))
 def forward(self,x,e,p,prior):
  vision=self.vis(x.float())+self.position
  dp=p-F.pad(p[:,:-1],(0,0,1,0))
  q=self.geom(torch.cat([p/self.scale,dp*8/self.scale],-1).flatten(1))[:,None]+self.query
  ctx=self.motion(e/self.escale)[:,None]+vision[:,75:76]
  att=self.att(q+ctx,vision,vision,need_weights=False)[0]
  z=self.readout(torch.cat((att,q,ctx.expand_as(q)),2)).float()
  with torch.autocast('cuda',enabled=False):
   delta=self.basis@z.view(len(z),5,4,3)
   u,v,w=(delta*delta.new_tensor([6.,2.,.35])).unbind(-1)
   h=prior[...,2];a=h+w
   return torch.stack([prior[...,0]+u*h.cos()-v*h.sin(),prior[...,1]+u*h.sin()+v*h.cos(),torch.atan2(a.sin(),a.cos())],-1)
class Both(nn.Module):
 def __init__(self):
  super().__init__()
  a=Refiner();self.nets=nn.ModuleList([a,copy.deepcopy(a)])
 def forward(self,*args):return [m(*args) for m in self.nets]
def targets(rank,p,y):
 def read_gt(i):
  a=torch.load(A/'train'/f'{i:06d}.pt',map_location='cpu',weights_only=True)
  assert a['start']==i
  return a['target']
 with ThreadPoolExecutor(4) as pool:
  gt=torch.cat(list(pool.map(read_gt,range(rank*16,N,128)))).cuda()
 assert gt.shape==p[:,76].shape and gt.isfinite().all()
 h=p[:,76,-1,2]
 offset=((p[:,:,-1,:2]-p[:,76:77,-1,:2])*torch.stack([-h.sin(),h.cos()],-1)[:,None]).sum(-1)
 mask=F.one_hot(torch.bucketize(offset,p.new_tensor([-2.35,-.65,.65,2.35])),5).transpose(1,2).bool()
 ade=(p[...,:2]-gt[:,None,:,:2]).norm(dim=-1).mean(-1)[:,None]
 best=y[:,None].masked_fill(~mask,-torch.inf).amax(-1,keepdim=True)
 ok=mask.any(-1)
 idx=torch.stack([ade.masked_fill(~b,torch.inf).argmin(-1) for b in [mask,mask&(y[:,None]==best)]],1)
 row=torch.arange(len(idx),device=p.device)[:,None,None]
 values=y[row,idx]
 assert (values[:,1][ok]>=values[:,0][ok]).all() and ok[:,2].all()
 stats=torch.stack([ok.sum(0).double(),((idx[:,0]!=idx[:,1])&ok).sum(0).double(),*(values[:,j].double().masked_fill(~ok,0).sum(0) for j in range(2))])
 dist.all_reduce(stats)
 return p[row,idx],ok.float(),dict(occupied=stats[0].tolist(),different=stats[1].tolist(),target_pdms=(100*stats[2:]/stats[0]).tolist())
def loss(pred,t,mask):
 xy=pred[...,:2]-t[...,:2];a=pred[...,2]-t[...,2]
 f=xy.norm(dim=-1)+2*torch.atan2(a.sin(),a.cos()).abs()
 return ((f.mean(-1)*mask).sum(1)/mask.sum(1)).mean()
def fit(rank):
 assert read_check() and not (Z/'heads.pt').exists()
 tic=monotonic();x,e,p,y,c,w,order=load_all(rank)
 label,mask,stats=targets(rank,p,y)
 raw=p[:,76];prior=p[:,[66,71,76,81,86]]
 torch.manual_seed(42)
 m=DDP(Both().cuda(),device_ids=[rank],static_graph=True)
 opt=torch.optim.AdamW(m.parameters(),lr=.0003,weight_decay=.01,fused=True)
 sch=torch.optim.lr_scheduler.OneCycleLR(opt,.0003,total_steps=STEPS,pct_start=.05,cycle_momentum=False)
 curves=[];avg=torch.zeros(2,device='cuda')
 for i,ix in enumerate(order):
  opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.bfloat16):out=m(x[ix],e[ix],raw[ix],prior[ix])
  if not i:assert torch.equal(*out) and torch.allclose(out[0],prior[ix],atol=1e-5)
  val=torch.stack([loss(z,label[ix,j],mask[ix]) for j,z in enumerate(out)])
  val.sum().backward()
  for net in m.module.nets:nn.utils.clip_grad_norm_(net.parameters(),1.)
  opt.step();sch.step();avg+=val.detach()
  if (i+1)%404==0:
   dist.all_reduce(avg);assert torch.isfinite(avg).all()
   if not rank:
    curves.append(dict(step=i+1,seconds=monotonic()-tic,means=(avg/(8*404)).tolist()))
    print(curves[-1],flush=True)
   avg.zero_()
 dist.barrier()
 if not rank:
  cfg=dict(CFG,k=89,variants=NAMES,loss_weights=dict(ADE=1.,wrapped_angle=2.),statistics=stats,order=str(A/'order_{rank}.npy'))
  torch.save(dict(state=m.module.state_dict(),config=cfg),Z/'heads.tmp');(Z/'heads.tmp').replace(Z/'heads.pt')
  (Z/'fit_receipt.json').write_text(json.dumps(dict(config=cfg,elapsed=monotonic()-tic,curves=curves,draws=STEPS*256),indent=2))
 dist.barrier();return m.module
@torch.inference_mode()
def emit(rank,m):
 m.eval();critics=[judge('research_v7','flat.'),judge('research_v2','structured.')]
 for train in (False,True):
  for i in (range(rank*16,N,128) if train else range(rank*8,12146,64)):
   path=Z/('bank' if train else 'pred')/(f'{i:06}.npz' if train else f'{i:05}.npz')
   if path.exists():continue
   toks,x,e=load(i,train)
   with np.load((R/'labels' if train else A/'warps')/path.name) as z:
    assert z['tokens'].tolist()==toks
    p=torch.tensor(z['candidate_trajectories' if train else 'warps'],device='cuda').float()
    d=dict(tokens=toks,start=i,logs=z['logs'])
   raw=p[:,12];x=x.cuda();e=e.cuda()
   bank=torch.cat([raw[:,None],*m(x,e,raw,p[:,[2,7,12,17,22]])],1)
   assert bank.shape==(len(toks),11,8,3) and bank.isfinite().all()
   d['poses']=bank.cpu().numpy()
   if not train:
    v=torch.stack([utility(net(x,e,bank)) for net in critics],-1)
    assert v.isfinite().all()
    d['utility']=v.cpu().numpy()
   with path.with_suffix('.tmp').open('wb') as f:np.savez(f,**d)
   path.with_suffix('.tmp').replace(path)
  dist.barrier()
  if not rank and not train:
   assert len(list((Z/'pred').glob('*.npz')))==1519
   (Z/'predicted.json').write_text(json.dumps(dict(scenes=12146,blocks=1519,checkpoint=str(Z/'heads.pt'))))
if __name__=='__main__':
 if 'merge' in sys.argv:
  assert (Z/'predicted.json').exists() and len(list((Z/'bank').glob('*.npz')))==math.ceil(N/16)
  (Z/'encoded.json').write_text(json.dumps(dict(valid=True,scenes=N,k=11)))
 else:
  rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);assert int(os.environ['WORLD_SIZE'])==8
  torch.backends.cuda.matmul.allow_tf32=False;dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
  if (Z/'fit_receipt.json').exists():
   m=Both().cuda();m.load_state_dict(torch.load(Z/'heads.pt',map_location='cpu',weights_only=True)['state'])
  else:m=fit(rank)
  emit(rank,m);dist.destroy_process_group()
