from pathlib import Path
"""Official World4Scorer predictor on SGDrive and Edge observations."""
from matched_fit import *
from edge_fusion import evidence
from union_fit import load_all,read_check as union_ready
from control_search import utility
from omegaconf import OmegaConf
Z=D/'research_v22';W=D/'references/World4Scorer'
sys.path.insert(0,str(W/'navsim/agents'))
from drivoR.shared_future_predictor import SharedFuturePredictor
assert Path(sys.modules[SharedFuturePredictor.__module__].__file__).resolve()==W/'navsim/agents/drivoR/shared_future_predictor.py'
config=OmegaConf.load(W/'navsim/planning/script/config/common/agent/drivoR.yaml').config
assert (config.tf_d_model,config.scorer_ref_num,config.realized_emb_dim)==(256,4,384)
ARMS=['outcome','scene','realized']
def assembly(rank):
 x,e,p,y,c,w,order=load_all(rank)
 def aux(i):
  t,b,l=evidence(i,True)
  z=torch.load(A/'train'/f'{i:06}.pt',map_location='cpu',weights_only=True)
  assert t==z['tokens'] and z['start']==i
  return b[:,:28].contiguous(),z['target'].float()
 with ThreadPoolExecutor(4) as pool:
  edge,gt=(torch.cat(v).cuda() for v in zip(*pool.map(aux,range(rank*16,N,128))))
 ids=np.arange(len(x));ids=(ids//16)*128+rank*16+ids%16
 target=torch.tensor(np.load(Z/'future.npy',mmap_mode='r')[ids],device='cuda')
 assert len(edge)==len(x) and gt.shape==p[:,0].shape
 return x,e,edge,p,y,c,w,gt,target,order
class Forecast(nn.Module):
 def __init__(self):
  super().__init__()
  self.input=nn.Sequential(nn.LayerNorm(1536),nn.Linear(1536,256))
  self.front=nn.Sequential(nn.LayerNorm(2048),nn.Linear(2048,256))
  self.ego=nn.Sequential(nn.Linear(20,128),nn.SiLU(),nn.Linear(128,256))
  self.pos=nn.Parameter(.02*torch.randn(1,179,256))
  self.q=nn.Parameter(.02*torch.randn(1,16,256))
  self.pool=nn.MultiheadAttention(256,4,batch_first=True)
  self.embed=nn.Sequential(nn.Linear(24,256),nn.LayerNorm(256),nn.ReLU(),nn.Linear(256,256))
  self.pred=SharedFuturePredictor(config)
  self.out=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,256),nn.SiLU(),nn.Linear(256,15))
  self.register_buffer('scale',torch.tensor([40.,12.,1.]))
  self.register_buffer('escale',torch.tensor([1.,1.,1.,1.,10.,2.,3.,3.]+[12.,3.,.5]*4))
 def scene(self,x,e,b):
  kv=torch.cat([self.input(x.float()),self.front(b.float())],1)+self.pos
  ego=self.ego(e/self.escale)[:,None]
  sf=self.pool(self.q+ego,kv,kv,need_weights=False)[0]+self.q
  return sf,ego
 def read(self,sf,ego,p):
  q=self.embed((p.detach()/self.scale).flatten(2))
  return self.out(self.pred(q,sf)+ego).float()
 def forward(self,x,e,b,p,g):
  sf,ego=self.scene(x,e,b)
  z=self.read(sf,ego,p)
  q=self.embed((g.detach()/self.scale).flatten(1))[:,None]
  h=self.pred(q,sf.detach())
  return z,self.pred.realized_head(h[:,0]).float()
class Test(nn.Module):
 def __init__(self):
  super().__init__();a=Forecast();self.nets=nn.ModuleList([a,copy.deepcopy(a),copy.deepcopy(a)])
 def forward(self,x,e,b,p,g):
  state=torch.cuda.get_rng_state();out=[]
  for j,net in enumerate(self.nets):
   torch.cuda.set_rng_state(state)
   out.append(net(x,e,b,p,g if j==2 else torch.zeros_like(g)))
  return out
def fit(rank):
 assert union_ready() and not (Z/'heads.pt').exists() and json.loads((Z/'bank.json').read_text())['scenes']==N
 tic=monotonic();x,e,b,p,y,c,w,g,target,order=assembly(rank)
 torch.manual_seed(42);m=DDP(Test().cuda(),device_ids=[rank],static_graph=True,gradient_as_bucket_view=True)
 torch.cuda.manual_seed(42+rank)
 opt=torch.optim.AdamW(m.parameters(),lr=.0003,weight_decay=.01,fused=True)
 sch=torch.optim.lr_scheduler.OneCycleLR(opt,.0003,total_steps=STEPS,pct_start=.05,cycle_momentum=False)
 curves=[];avg=torch.zeros(3,5,device='cuda');scale=e.new_tensor([[1,.2,.5,.5,q] for q in [0,1,1]])
 for i,ix in enumerate(order):
  opt.zero_grad(set_to_none=True)
  j=slice(64) if not i%2 else slice(64,89)
  with torch.autocast('cuda',dtype=torch.bfloat16):out=m(x[ix],e[ix],b[ix],p[ix,j],g[ix])
  vals=torch.stack([torch.cat([losses(z,y[ix,j],c[ix,j],w[ix,j]),(1-F.cosine_similarity(h,target[ix])).mean().view(1)]) for z,h in out])
  if not i:
   assert torch.allclose(vals[:,:4],vals[:1,:4].expand(3,4),atol=.001)
   if not rank:print('initial',vals.tolist(),flush=True)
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
  cfg=dict(CFG,variants=ARMS,k=[64,25],order=str(A/'order_{rank}.npy'),loss_weights=scale.tolist(),world4scorer=dict(layers=4,width=256,heads=1,realized=384),targets=json.loads((Z/'bank.json').read_text()),deployment='SGDrive RL anchor + Edge F0')
  torch.save(dict(state=m.module.state_dict(),config=cfg),Z/'heads.tmp');(Z/'heads.tmp').replace(Z/'heads.pt')
  (Z/'fit_receipt.json').write_text(json.dumps(dict(config=cfg,elapsed=monotonic()-tic,curves=curves,draws=STEPS*256),indent=2))
 dist.barrier();return m.module
@torch.inference_mode()
def emit(rank,m):
 m.eval()
 for i in range(rank*8,12146,64):
  name=f'{i:05}.npz';path=Z/'pred'/name
  if path.exists():continue
  t,x,e=load(i,False);u,ed,l=evidence(i,False)
  with np.load(D/'research_v19/pred'/name) as f:
   assert f['tokens'].tolist()==t==u and f['logs'].tolist()==l
   p=torch.tensor(f['poses'],device='cuda')
  x=x.cuda();ed=ed[:,:28].cuda();e=e.cuda()
  ctx=[net.scene(x,e,ed) for net in m.nets]
  vals=torch.stack([torch.cat([utility(net.read(a,b,q)) for q in p.split([6,25,16],1)],1) for net,(a,b) in zip(m.nets,ctx)],1)
  assert vals.shape==(len(t),3,47) and vals.isfinite().all()
  with path.with_suffix('.tmp').open('wb') as g:np.savez(g,tokens=t,logs=l,arms=ARMS,poses=p.cpu().numpy(),scores=vals.cpu().numpy())
  path.with_suffix('.tmp').replace(path)
if __name__=='__main__':
 if 'merge' in sys.argv:
  assert (Z/'fit_receipt.json').exists() and len(list((Z/'pred').glob('*.npz')))==1519
  (Z/'predicted.json').write_text(json.dumps(dict(scenes=12146,blocks=1519,arms=ARMS,checkpoint=str(Z/'heads.pt'))))
 else:
  rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);assert int(os.environ['WORLD_SIZE'])==8
  torch.backends.cuda.matmul.allow_tf32=False;dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
  if (Z/'fit_receipt.json').exists():
   m=Test().cuda();m.load_state_dict(torch.load(Z/'heads.pt',map_location='cpu',weights_only=True)['state'])
  else:m=fit(rank)
  emit(rank,m);dist.destroy_process_group()
