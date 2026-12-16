"""SGDrive scene tokens -> route posterior. Matched current-scene supervision. GPU only."""
from matched_fit import *
from intent_model import expand
Z=D/'research_v37'
variants=['imitation','feasible','quality','factorized']
cfg=dict(CFG,variants=variants,source='V3 NAVTRAIN 5 lateral x 5 timing, V33 reference human, V2 scene',
         offsets=[-3.4,-1.3,0,1.3,3.4],temperature=.08,sigma=.65,
         loss_weights={'route_ce':1.,'mean_v1_bce_last_arm':1.},aux=['NC','DAC','DDC','TTC','progress','comfort'],
         deployment='SGDrive RL, 5 routes and frozen World4Scorer, own issued history',padding='rank local to 404 batches')
class Route(Judge):
 def __init__(self):
  super().__init__();self.readout[-1]=nn.Linear(128,7)
class Four(nn.Module):
 def __init__(self):
  super().__init__();a=Route();self.nets=nn.ModuleList([a]+[copy.deepcopy(a) for _ in range(3)])
 def forward(self,x,e,p):
  z=torch.stack([m(x,e,p) for m in self.nets]).reshape(4,len(e),5,5,7)
  return z[...,0].mean(-1),z[-1,...,1:].reshape(len(e),25,6)
def targets(p,g,c,y):
 # Same route at the native timing, compare normal displacement in ego frame.
 h=p[:,12:13,:,2]
 d=p[:,2::5,:,:2]-g[:,None,:,:2]
 logit=-(d[...,1]*h.cos()-d[...,0]*h.sin()).square().mean(-1)/(2*cfg['sigma']**2)
 ok=(c[...,:4]==1.).all(-1)
 best=y.masked_fill(~ok,-1.).view(-1,5,5).amax(-1)
 valid=(best>=0)|~ok.any(-1,keepdim=True)
 mask=logit.masked_fill(~valid,-torch.inf)
 q=mask+best/cfg['temperature']
 return torch.stack([logit,mask,q,q]).softmax(-1),ok.any(-1)
def fit(rank):
 assert not (Z/'heads.pt').exists() and json.loads((R/'COMPLETE.json').read_text())['valid_complete_labels']==N*25
 start=monotonic()
 x,e,p,y,c,w,order=gather(rank)
 ids=np.concatenate([np.arange(i,min(i+16,N)) for i in range(rank*16,N,128)])
 with np.load(D/'research_v33/train.npz') as src:
  assert [json.loads(r)['token'] for r in open(A/'train.jsonl')]==src['tokens'].tolist()
  assert torch.equal(p[:,12],torch.tensor(src['p'][ids,0],device='cuda'))
  g=torch.as_tensor(src['g'][ids],device='cuda').float()
 target,ok=targets(p,g,c,y)
 assert torch.isfinite(target).all() and torch.equal(target[2],target[3])
 diag=torch.stack([(~ok).sum(),(target[0].argmax(-1)!=target[1].argmax(-1)).sum(),(target[1].argmax(-1)!=target[2].argmax(-1)).sum()])
 dist.all_reduce(diag)
 torch.manual_seed(42)
 model=DDP(Four().cuda(),device_ids=[rank],static_graph=True,gradient_as_bucket_view=True)
 opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01,fused=True)
 sched=torch.optim.lr_scheduler.OneCycleLR(opt,.0003,total_steps=STEPS,pct_start=.05,cycle_momentum=False)
 totals=torch.zeros(5,device='cuda');curves=[]
 for i,ix in enumerate(order):
  opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.bfloat16):z,aux=model(x[ix],e[ix],p[ix])
  loss=-(target[:,ix]*z.log_softmax(-1)).sum(-1).mean(-1)
  b=F.binary_cross_entropy_with_logits(aux,c[ix]);(loss.sum()+b).backward()
  for m in model.module.nets:nn.utils.clip_grad_norm_(m.parameters(),1.)
  opt.step();sched.step()
  totals+=torch.cat([loss.detach(),b.detach()[None]])
  if (i+1)%404==0:
   dist.all_reduce(totals);assert torch.isfinite(totals).all()
   if not rank:
    curves.append(dict(step=i+1,means=(totals/(8*404)).tolist(),seconds=monotonic()-start))
    print(curves[-1],flush=True)
   totals.zero_()
 dist.barrier()
 if not rank:
  torch.save(dict(state=model.module.state_dict(),config=cfg),Z/'heads.tmp');(Z/'heads.tmp').replace(Z/'heads.pt')
  (Z/'fit_receipt.json').write_text(json.dumps(dict(config=cfg,elapsed=monotonic()-start,curves=curves,draws=STEPS*256,none_safe_mask_changes_quality_changes=diag.tolist()),indent=2))
 dist.barrier()
 return model.module
@torch.inference_mode()
def emit(rank,m):
 m.eval();out=[];idx=[]
 with np.load(D/'research_v28/student.npz') as q:
  t=q['tokens'];sg=q['poses'][:,0];assert q['arms'][0]=='rl'
 for i in range(rank*8,12146,64):
  tok,x,e=load(i,False);assert tok==t[i:i+8].tolist()
  p=expand(torch.tensor(sg[i:i+8],device='cuda'))
  z,_=m(x.cuda(),e.cuda(),p)
  out.append(z.softmax(-1).transpose(0,1));idx.extend(range(i,i+len(tok)))
 with (Z/f'part{rank}.npz').open('wb') as f:np.savez(f,idx=idx,tokens=t[idx],prob=torch.cat(out).cpu().numpy())
def merge():
 t=np.load(D/'research_v28/student.npz')['tokens'];pr=np.full((len(t),4,5),np.nan,np.float32)
 for i in range(8):
  with np.load(Z/f'part{i}.npz') as q:
   ix=q['idx'];assert np.array_equal(t[ix],q['tokens']) and np.isnan(pr[ix]).all()
   pr[ix]=q['prob']
 assert np.isfinite(pr).all() and np.allclose(pr.sum(-1),1) and len(t)==12146
 np.savez(Z/'predicted.npz',tokens=t,prob=pr,arms=variants)
 (Z/'predicted.json').write_text(json.dumps(dict(scenes=len(t),checkpoint=str(Z/'heads.pt'),cmd=sys.argv)))
if __name__=='__main__':
 if 'merge' in sys.argv:merge()
 else:
  rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);assert int(os.environ['WORLD_SIZE'])==8
  torch.backends.cuda.matmul.allow_tf32=False;dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
  if (Z/'fit_receipt.json').exists():
   m=Four().cuda();m.load_state_dict(torch.load(Z/'heads.pt',map_location='cpu',weights_only=True)['state'])
  else:m=fit(rank)
  emit(rank,m);dist.destroy_process_group()
