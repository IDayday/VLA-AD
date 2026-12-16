"""Separate context-independent feasibility from set-relative utility and progress."""
from forecast_fit import *
Z=D/'research_v25'
ARMS=['independent','late','split']
class Partition(Forecast):
 def __init__(self,mode):
  super().__init__()
  self.mode=mode
  self.pred.realized_head.requires_grad_(False)
 def one(self,layer,x,sf):
  a=layer.self_attn_norm(x)
  u=layer.self_attn(a.reshape(-1,1,256)).reshape_as(a)
  x=x+layer.self_attn_drop_path(layer.self_attn_ls(u))
  x=x+layer.cross_attn_drop_path(layer.cross_attn_ls(layer.cross_attn(layer.cross_attn_norm_q(x),layer.cross_attn_norm_kv(sf))))
  return x+layer.mlp_drop_path(layer.mlp_ls(layer.mlp(layer.mlp_norm(x))))
 def read(self,sf,ego,p):
  h=self.embed((p.detach()/self.scale).flatten(2))
  layers=self.pred.predictor.layers
  for layer in layers[:-1]:h=self.one(layer,h,sf)
  def output(q):return self.out(self.pred.out_norm(q)+ego).float()
  last=layers[-1]
  if self.mode=='independent':return output(self.one(last,h,sf))
  if self.mode=='late':return output(last(h,sf))
  state=torch.cuda.get_rng_state() if self.training else None
  rel=output(last(h,sf))
  if state is not None:torch.cuda.set_rng_state(state)
  own=output(self.one(last,h,sf))
  return torch.cat([rel[...,:1],own[...,1:5],rel[...,5:6],own[...,6:]],-1)
class Branches(nn.Module):
 def __init__(self):
  super().__init__();a=Partition(ARMS[0])
  self.nets=nn.ModuleList([a,copy.deepcopy(a),copy.deepcopy(a)])
  for m,k in zip(self.nets,ARMS):m.mode=k
 def forward(self,x,e,b,p):
  state=torch.cuda.get_rng_state();out=[]
  for net in self.nets:
   torch.cuda.set_rng_state(state)
   out.append(net.read(*net.scene(x,e,b),p))
  return out
def train(rank):
 assert union_ready() and not (Z/'heads.pt').exists()
 tic=monotonic();x,e,p,y,c,w,order=load_all(rank)
 def aux(i):
  t,b,_=evidence(i,True)
  assert t==torch.load(A/'train'/f'{i:06}.pt',map_location='cpu',weights_only=True)['tokens']
  return b[:,:28].contiguous()
 with ThreadPoolExecutor(4) as pool:b=torch.cat(list(pool.map(aux,range(rank*16,N,128)))).cuda()
 assert len(b)==len(x)
 torch.manual_seed(42);m=DDP(Branches().cuda(),device_ids=[rank],static_graph=True,gradient_as_bucket_view=True)
 torch.cuda.manual_seed(42+rank)
 opt=torch.optim.AdamW(m.parameters(),lr=.0003,weight_decay=.01,fused=True)
 sch=torch.optim.lr_scheduler.OneCycleLR(opt,.0003,total_steps=STEPS,pct_start=.05,cycle_momentum=False)
 curves=[];avg=torch.zeros(3,4,device='cuda');scale=e.new_tensor([1,.2,.5,.5])
 for i,ix in enumerate(order):
  opt.zero_grad(set_to_none=True)
  j=slice(64) if not i%2 else slice(64,89)
  with torch.autocast('cuda',dtype=torch.bfloat16):out=m(x[ix],e[ix],b[ix],p[ix,j])
  vals=torch.stack([losses(z,y[ix,j],c[ix,j],w[ix,j]) for z in out])
  if i==0:
   assert torch.equal(out[2][...,[0,5]],out[1][...,[0,5]]) and torch.equal(out[2][...,1:5],out[0][...,1:5]) and torch.equal(out[2][...,6:],out[0][...,6:])
   if not rank:print('matched split',vals.tolist(),flush=True)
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
  cfg=dict(CFG,variants=ARMS,k=[64,25],order=str(A/'order_{rank}.npy'),loss_weights=scale.tolist(),architecture='World4Scorer, 3 independent blocks and variant-specific tied final block',deployment='SGDrive RL anchor + Edge F0')
  torch.save(dict(state=m.module.state_dict(),config=cfg),Z/'heads.tmp');(Z/'heads.tmp').replace(Z/'heads.pt')
  (Z/'fit_receipt.json').write_text(json.dumps(dict(config=cfg,elapsed=monotonic()-tic,curves=curves,draws=STEPS*256),indent=2))
 dist.barrier();return m.module
@torch.inference_mode()
def predict(rank,m):
 m.eval()
 for i in range(rank*8,12146,64):
  name=f'{i:05}.npz';path=Z/'pred'/name
  assert not path.exists()
  t,x,e=load(i,False);u,ed,l=evidence(i,False)
  with np.load(D/'research_v22/pred'/name) as f:
   assert f['tokens'].tolist()==t==u and f['logs'].tolist()==l
   p=torch.tensor(f['poses'],device='cuda')
  vals=[];diff=[];alt=[]
  for net in m.nets:
   a,b=net.scene(x.cuda(),e.cuda(),ed[:,:28].cuda())
   parts=[net.read(a,b,q) for q in p.split([6,25,16],1)]
   other=net.read(a,b,p[:,:31])[:,:6]
   delta=(other-parts[0]).abs()
   diff.append(torch.cat([delta[...,1:5],delta[...,6:]],2).amax((1,2)))
   alt.append(utility(other))
   vals.append(utility(torch.cat(parts,1)))
  v=torch.stack(vals,1);d=torch.stack(diff,1);o=torch.stack(alt,1)
  assert all(r.isfinite().all() for r in [v,d,o])
  with path.with_suffix('.tmp').open('wb') as g:np.savez(g,tokens=t,logs=l,arms=ARMS,poses=p.cpu().numpy(),scores=v.cpu().numpy(),diff=d.cpu().numpy(),alt=o.cpu().numpy())
  path.with_suffix('.tmp').replace(path)
if __name__=='__main__':
 if 'merge' in sys.argv:
  assert (Z/'fit_receipt.json').exists() and len(list((Z/'pred').glob('*.npz')))==1519
  (Z/'predicted.json').write_text(json.dumps(dict(scenes=12146,blocks=1519,arms=ARMS,checkpoint=str(Z/'heads.pt'))))
 else:
  rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);assert int(os.environ['WORLD_SIZE'])==8
  torch.backends.cuda.matmul.allow_tf32=False;dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
  predict(rank,train(rank));dist.destroy_process_group()
