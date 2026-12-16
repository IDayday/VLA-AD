from matched_fit import *
from union_fit import load_all,read_check as union_ready
from refiner_fit import Refiner,targets
def loss(pred,t,mask):
 xy=pred[...,:2]-t[...,:2];a=pred[...,2]-t[...,2]
 f=xy.norm(dim=-1)+2*torch.atan2(a.sin(),a.cos()).abs()
 return ((f.mean(-1)*mask).sum(1)/mask.sum(1).clamp_min(1)).mean()
from control_search import utility,judge
Z=D/'research_v21';REF=D/'research_v15'
ARMS=['sg','front','edge','sg_front','fusion','fusion_mask']
def evidence(i,train):
 b=torch.load(Z/('navtrain' if train else 'navtest')/f'{i:06}.pt',map_location='cpu',weights_only=True)
 assert b['start']==i
 return b['tokens'],b['features'],b['logs']
def gather_all(rank):
 x,e,p,y,c,w,order=load_all(rank)
 label,mask,stats=targets(rank,p,y)
 h=p[:,76,-1,2]
 offset=((p[:,:,-1,:2]-p[:,76:77,-1,:2])*torch.stack([-h.sin(),h.cos()],-1)[:,None]).sum(-1)
 group=torch.bucketize(offset,p.new_tensor([-2.35,-.65,.65,2.35]))
 good=(F.one_hot(group,5).bool()&(y>0).unsqueeze(-1)).any(1)
 removed=(mask.bool()&~good).long().sum(0)
 dist.all_reduce(removed);stats['zero_bins']=removed.tolist()
 empty=(~good.any(1)).long().sum();dist.all_reduce(empty)
 stats['no_positive_scenes']=empty.item()
 assert sum(stats['zero_bins'])==66741,stats
 mask=torch.stack([mask,good.float()],1)
 edge=torch.empty((len(x),88,2048),device='cuda',dtype=torch.bfloat16)
 extra=[torch.empty((len(x),5,*a.shape[2:]),device='cuda') for a in [p,y,c,w]]
 def part(i):
  t,feat,l=evidence(i,True)
  with np.load(REF/'labels'/f'{i:06}.npz') as a:
   assert a['tokens'].tolist()==t and a['start']==i
   return (feat,*[torch.from_numpy(a[k][:,6:]).float() for k in ('candidate_trajectories','official_total','official_components','corners')])
 j=0
 with ThreadPoolExecutor(4) as pool:
  for vals in pool.map(part,range(16*rank,N,128)):
   for a,b in zip([edge,*extra],vals):a[j:j+len(b)].copy_(b)
   j+=len(vals[0])
 assert j==len(x) and edge.isfinite().all()
 extra[-1].div_(4.)
 return x,edge,e,[torch.cat([a,b],1) for a,b in zip([p,y,c,w],extra)],label[:,1].contiguous(),mask,stats,order
class Net(nn.Module):
 def __init__(self):
  super().__init__()
  self.inputs=nn.Linear(2048,128)
  self.pe=nn.Parameter(torch.randn(1,239,128)*.02)
  self.queries=nn.Parameter(torch.randn(1,16,128)*.02)
  self.mem=nn.MultiheadAttention(128,4,batch_first=True)
  self.norm=nn.LayerNorm(128)
  self.project=nn.Linear(128,256)
  self.motion=Refiner();self.score=Judge()
  for dec in [self.motion,self.score]:
   dec.vis=nn.Identity();del dec.position
 def scene(self,x,ed,k):
  # Separate source normalization, shared equal-width projection.
  parts=[]
  if k in ['sg','sg_front','fusion','fusion_mask']:
   parts.append(self.inputs(F.pad(F.layer_norm(x.float(),(1536,)),(0,512)))+self.pe[:,:151])
  if k!='sg':
   n=28 if k in ['front','sg_front'] else 88
   parts.append(self.inputs(F.layer_norm(ed[:,:n].float(),(2048,)))+self.pe[:,151:151+n])
  v=torch.cat(parts,1);q=self.queries.expand(len(x),-1,-1)
  z=self.norm(q+self.mem(q,v,v,need_weights=False)[0])
  return self.project(z).chunk(2,-1)
 def decode(self,a,e,p,generative=False,prior=None):
  head=self.motion if generative else self.score
  dp=p-F.pad(p[:,:,:-1],(0,0,1,0))
  q=head.geom(torch.cat([p/head.scale,dp*8/head.scale],-1).flatten(2))
  if generative:q=q+head.query
  ctx=head.motion(e/head.escale)[:,None]+a[:,:1]
  feat=head.att(q+ctx,a,a,need_weights=False)[0]
  z=head.readout(torch.cat([feat,q,ctx.expand_as(q)],2)).float()
  if not generative:return z
  with torch.autocast('cuda',enabled=False):
   delta=self.motion.basis@z.view(len(z),5,4,3)
   u,v,w=(delta*delta.new_tensor([6.,2.,.35])).unbind(-1)
   h=prior[...,2];yaw=h+w
   return torch.stack([prior[...,0]+u*h.cos()-v*h.sin(),prior[...,1]+u*h.sin()+v*h.cos(),torch.atan2(yaw.sin(),yaw.cos())],-1)
 def forward(self,x,ed,e,p,k):
  a,b=self.scene(x,ed,k)
  return self.decode(a,e,p[:,76:77],True,p[:,[66,71,76,81,86]]),self.decode(b,e,p.detach())
class Variants(nn.Module):
 def __init__(self):
  super().__init__();a=Net();self.nets=nn.ModuleList([a]+[copy.deepcopy(a) for _ in range(len(ARMS)-1)])
 def forward(self,*args):return [a(*args,k) for a,k in zip(self.nets,ARMS)]
def objective(z,y,c,w):
 def one(ix):return losses(z[:,ix],y[:,ix],c[:,ix],w[:,ix])
 return (one(slice(64))+one(slice(64,89))+one([76,89,90,91,92,93]))/3
def fit(rank):
 assert union_ready() and not (Z/'heads.pt').exists()
 tic=monotonic();x,ed,e,bank,lab,mask,stats,order=gather_all(rank)
 torch.manual_seed(42);m=DDP(Variants().cuda(),device_ids=[rank],static_graph=True,gradient_as_bucket_view=True)
 opt=torch.optim.AdamW(m.parameters(),lr=.0003,weight_decay=.01,fused=True)
 sch=torch.optim.lr_scheduler.OneCycleLR(opt,.0003,total_steps=STEPS,pct_start=.05,cycle_momentum=False)
 curves=[];avg=torch.zeros(len(ARMS),5,device='cuda');scale=e.new_tensor([1,1,.2,.5,.5])
 for i,ix in enumerate(order):
  opt.zero_grad(set_to_none=True)
  p,y,c,w=[a[ix] for a in bank]
  with torch.autocast('cuda',dtype=torch.bfloat16):out=m(x[ix],ed[ix],e[ix],p)
  vals=torch.stack([torch.cat([loss(g,lab[ix],mask[ix,int(tag=="fusion_mask")]).view(1),objective(z,y,c,w)]) for tag,(g,z) in zip(ARMS,out)])
  if not i:
   assert all(torch.allclose(g,p[:,[66,71,76,81,86]],atol=1e-5) for g,z in out)
   if not rank:print('initial',vals.tolist(),stats,flush=True)
  if (i+1)%50==0:
   flag=vals.detach().isfinite().all().long()
   dist.all_reduce(flag);assert flag.item()==8
  (vals*scale).sum().backward()
  for net in m.module.nets:nn.utils.clip_grad_norm_(net.parameters(),1.)
  opt.step();sch.step();avg+=vals.detach()
  if (i+1)%404==0:
   dist.all_reduce(avg);assert torch.isfinite(avg).all()
   if not rank:
    curves.append(dict(step=i+1,means=(avg/(8*404)).tolist(),seconds=monotonic()-tic,peak_mib=torch.cuda.max_memory_allocated()/2**20))
    print(curves[-1],flush=True)
   avg.zero_()
 dist.barrier()
 if not rank:
  cfg=dict(CFG,variants=ARMS,k=94,action_target=stats,order=str(A/'order_{rank}.npy'),loss_weights=scale.tolist(),registers=16,edge=json.loads((Z/'packed.json').read_text()),deployment='SGDrive RL anchor plus frozen visual context')
  torch.save(dict(state=m.module.state_dict(),config=cfg),Z/'heads.tmp');(Z/'heads.tmp').replace(Z/'heads.pt')
  (Z/'fit_receipt.json').write_text(json.dumps(dict(config=cfg,elapsed=monotonic()-tic,curves=curves,draws=STEPS*256),indent=2))
 dist.barrier();return m.module
@torch.inference_mode()
def emit(rank,m):
 m.eval()
 judges=[judge('research_v7','flat.'),judge('research_v2','structured.')]
 for i in range(rank*8,12146,64):
  name=f'{i:05}.npz';path=Z/'pred'/name
  if path.exists():continue
  t,x,e=load(i,False);u,ed,l=evidence(i,False)
  with np.load(REF/'pred'/name) as a,np.load(A/'warps'/name) as b,np.load(D/'navtest/pred'/name) as d:
   assert a['tokens'].tolist()==b['tokens'].tolist()==d['tokens'].tolist()==t==u and l==a['logs'].tolist()
   p=torch.tensor(np.concatenate([a['poses'][:,[0,6,7,8,9,10]],b['warps'],d['rl_bank']],axis=1),device='cuda')
   assert torch.equal(p[:,0],p[:,18]) and torch.equal(p[:,0],p[:,31])
  x=x.cuda();ed=ed.cuda();e=e.cuda()
  ctx=[net.scene(x,ed,k) for net,k in zip(m.nets,ARMS)]
  generated=torch.cat([p[:,:1]]+[net.decode(a,e,p[:,:1],True,p[:,[8,13,18,23,28]]) for net,(a,b) in zip(m.nets,ctx)],1)
  both=torch.cat([p,generated],1)
  pred=torch.stack([utility(net.decode(b,e,both)) for net,(a,b) in zip(m.nets,ctx)],1)
  values=torch.stack([utility(net(x,e,generated)) for net in judges],-1)
  frozen=(values-values[:,:1]).amin(-1)
  assert torch.isfinite(pred).all() and generated.shape==(len(t),31,8,3) and torch.isfinite(frozen).all()
  assert torch.allclose(pred[:,:,0],pred[:,:,47],atol=1e-5)
  with path.with_suffix('.tmp').open('wb') as f:
   np.savez(f,tokens=t,logs=l,arms=ARMS,poses=p.cpu().numpy(),scores=pred[:,:,:47].cpu().numpy(),generated=generated.cpu().numpy(),own=pred[:,:,47:].cpu().numpy(),frozen=frozen.cpu().numpy())
  path.with_suffix('.tmp').replace(path)
if __name__=='__main__':
 if 'merge' in sys.argv:
  assert (Z/'fit_receipt.json').exists() and len(list((Z/'pred').glob('*.npz')))==1519
  (Z/'predicted.json').write_text(json.dumps(dict(scenes=12146,blocks=1519,arms=ARMS,checkpoint=str(Z/'heads.pt'))))
 else:
  rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);assert int(os.environ['WORLD_SIZE'])==8
  torch.backends.cuda.matmul.allow_tf32=False;dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
  if (Z/'fit_receipt.json').exists():
   m=Variants().cuda();m.load_state_dict(torch.load(Z/'heads.pt',map_location='cpu',weights_only=True)['state'])
  else:m=fit(rank)
  emit(rank,m);dist.destroy_process_group()
