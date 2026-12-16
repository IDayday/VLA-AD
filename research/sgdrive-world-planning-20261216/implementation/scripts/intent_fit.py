"""Single-seed comparison. Fresh scoring networks with one start, identical train exposures."""
from intent_model import *
from intent_labels import *
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from concurrent.futures import ThreadPoolExecutor
from time import monotonic
import sys,os
N=103288
STEPS=math.ceil(N/256)*24
CFG=dict(seed=42,epochs=24,lr=.0003,global_batch=256,train_size=N,weight_decay=.01,optimizer='fused AdamW',clip=1.,steps=STEPS,loss_weights=dict(utility=1.,listwise=.2,components=.5,corners=.5),deployment='SGDrive RL')
def load(i,train):
 path=(R/'train'/f'{i:06d}.pt') if train else (D/'navtest/features'/f'{i:05d}.pt')
 b=torch.load(path,map_location='cpu',weights_only=True)
 if train:assert b['start']==i
 else:
  assert b['idx'][0]==i
  for k in ['occ_hidden_state','dream_occ_hidden_state']:
   t=b['features'][k]
   b['features'][k]=t.float().reshape(len(t),5,5,5,5,1536).mean((2,4)).reshape(len(t),25,1536).bfloat16()
 return b['tokens'],*encode_dict(b['features'])
def gather(rank):
 # rank i holds every eighth physical block. Span all 103288 scenes each epoch.
 order=np.load(R/'label_index.npy')
 meta,g,d=labels();n=sum(min(16,N-i) for i in range(rank*16,N,128))
 x=torch.empty((n,151,1536),device='cuda',dtype=torch.bfloat16)
 e=torch.empty((n,20),device='cuda')
 ids=[];off=0
 with ThreadPoolExecutor(4) as pool:
  for j,(t,a,b) in enumerate(pool.map(lambda i:load(i,True),range(rank*16,N,128))):
   i=rank*16+128*j;v=order[i:i+len(t)]
   assert t==[meta['tokens'][u] for u in v]
   x[off:off+len(t)].copy_(a);e[off:off+len(t)].copy_(b)
   ids.extend(v);off+=len(t)
 assert off==n
 return (x,e,*[torch.as_tensor(d[k][ids],device='cuda').float() for k in ('candidate_trajectories','official_total','official_components','corners')])
def fit(rank):
 assert (R/'encoded.json').exists() and not (R/'heads.pt').exists()
 tic=monotonic(); x,e,p,y,c,w=gather(rank)
 w.div_(4)
 steps=STEPS//24
 n=len(x);assert steps*32>=n
 rng=torch.Generator().manual_seed(42+rank);order=[]
 for epoch in range(24):
  seq=torch.randperm(n,generator=rng);order.append(torch.cat((seq,seq[:steps*32-n])))
 order=torch.stack(order).reshape(-1,32)
 assert len(order)==STEPS and order.flatten().bincount().min()>=24
 np.save(R/f'order_{rank}.npy',(order.numpy()//16)*128+rank*16+order.numpy()%16)
 order=order.cuda();torch.manual_seed(42)
 model=DDP(Pair().cuda(),device_ids=[rank],static_graph=True,gradient_as_bucket_view=True)
 opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01,fused=True)
 sched=torch.optim.lr_scheduler.OneCycleLR(opt,.0003,total_steps=STEPS,pct_start=.05,cycle_momentum=False)
 totals=torch.zeros(2,4,device='cuda');curves=[]
 for i,ix in enumerate(order):
  opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.bfloat16):a,b=model(x[ix],e[ix],p[ix])
  if not i:assert torch.allclose(a,b,rtol=.001,atol=.001)
  aa,bb=[losses(z,y[ix],c[ix],w[ix]) for z in (a,b)]
  loss=aa[0]+bb[0]+.2*(aa[1]+bb[1])+.5*(bb[2]+bb[3])
  loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.)
  opt.step();sched.step()
  totals+=torch.stack([aa.detach(),bb.detach()])
  if (i+1)%steps==0:
   dist.all_reduce(totals);assert torch.isfinite(totals).all()
   if rank==0:
    curves.append(dict(step=i+1,means=(totals/(8*steps)).tolist(),seconds=monotonic()-tic))
    print(curves[-1],flush=True)
   totals.zero_()
 dist.barrier()
 if rank==0:
  npids=np.concatenate([np.load(R/f'order_{j}.npy') for j in range(8)],0)
  freq=np.bincount(npids.flatten());assert len(freq)==N and freq.min()>=24
  receipt=dict(config=CFG,elapsed=monotonic()-tic,draws=int(freq.sum()),min=int(freq.min()),max=int(freq.max()),curves=curves)
  torch.save(dict(state=model.module.state_dict(),config=CFG),R/'heads.tmp')
  (R/'heads.tmp').replace(R/'heads.pt')
  (R/'fit_receipt.json').write_text(json.dumps(receipt,indent=2))
 dist.barrier()
 return model.module
@torch.inference_mode()
def infer(rank,m):
 out=R/'pred';out.mkdir(exist_ok=True)
 m.eval()
 for i in range(rank*8,12146,64):
  path=out/f'{i:05d}.npz'
  if path.exists():continue
  toks,x,e=load(i,False)
  with np.load(D/'navtest/pred'/path.name) as v:
   assert v['tokens'].tolist()==toks
   pool=torch.tensor(v['rl_bank'],device='cuda')
   with np.load(R/'warps'/path.name) as frozen:
    assert frozen['tokens'].tolist()==toks and set(frozen.files)=={'tokens','logs','warps'}
    choices=torch.tensor(frozen['warps'],device='cuda')
   assert torch.equal(choices[:,12],pool[:,0])
   result=dict(tokens=toks,logs=v['logs'],warps=choices.cpu().numpy())
  for code,poses in [('noise',pool),('warp',choices)]:
   a,b=m(x.cuda(),e.cuda(),poses);ix=torch.arange(len(toks),device='cuda')
   assert torch.isfinite(a).all() and torch.isfinite(b).all()
   for suffix,z,aux,hier in [('flat',a,False,False),('constrained',b,True,False),('hierarchy',b,True,True)]:
    if hier and code=='noise':continue
    key=code+'_'+suffix
    k=select(z,aux,hier)
    result[key]=poses[ix,k].cpu().numpy();result[key+'_choice']=k.cpu().numpy()
   result[code+'_flat_score']=a[...,0].sigmoid().cpu().numpy()
   result[code+'_components']=b.sigmoid().cpu().numpy()
  with path.with_suffix('.tmp').open('wb') as fp:np.savez(fp,**result)
  path.with_suffix('.tmp').replace(path)
if __name__=='__main__':
 if 'merge' in sys.argv:
  assert (R/'fit_receipt.json').exists()
  assert len(list((R/'pred').glob('*.npz')))==1519
  rec=[json.loads((R/f'replay_{j}.json').read_text()) for j in range(8)]
  n=sum(a['identical'] for a in rec);assert len(set(t for a in rec for t in a['tokens']))==n==242
  (R/'replay.json').write_text(json.dumps(dict(equal=n,device='GPU',batches=31,mode='warp_hierarchy')))
  (R/'predicted.json').write_text(json.dumps(dict(scenes=12146,blocks=1519,checkpoint=str(R/'heads.pt'),config=CFG)))
  print('all blocks emitted')
 else:
  rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank)
  assert int(os.environ['WORLD_SIZE'])==8
  torch.backends.cuda.matmul.allow_tf32=False
  dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
  if (R/'fit_receipt.json').exists():
   model=Pair().cuda();model.load_state_dict(torch.load(R/'heads.pt',weights_only=True,map_location='cpu')['state'],strict=True)
  else:model=fit(rank)
  infer(rank,model)
  dist.barrier();dist.destroy_process_group()
  import replay
  replay.check()
