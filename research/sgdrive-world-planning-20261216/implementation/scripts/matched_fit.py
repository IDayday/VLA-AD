"""Train matched judges. Input scene sequence fixed by the first pair, no validation fitting."""
from matched_model import *
from intent_fit import D,R as A,N,CFG,STEPS,load,ThreadPoolExecutor,dist,DDP,sys,os,json,np,monotonic
R=D/'research_v3'
CONFIG=dict(CFG,variants=['flat','structured','relative','blind_relative'],k=25,relative_loss='gain/loss/rescue/break equal BCE',init=42)
def block(i):
 toks,x,e=load(i,True)
 with np.load(R/'labels'/f'{i:06}.npz') as b:
  assert int(b['start'])==i and b['tokens'].tolist()==toks
  assert b['components'].tolist()==['NC','DAC','DDC','TTC','progress','comfort']
  p,y,c,w=[torch.from_numpy(b[k]).float() for k in ['candidate_trajectories','official_total','official_components','corners']]
 return x,e,p,y,c,w/4
def gather(rank):
 n=sum(min(16,N-i) for i in range(rank*16,N,128))
 result=[torch.empty((n,*shape),device='cuda',dtype=torch.bfloat16 if j==0 else torch.float32) for j,shape in enumerate([(151,1536),(20,),(25,8,3),(25,),(25,6),(25,8)])]
 off=0
 with ThreadPoolExecutor(4) as pool:
  for data in pool.map(block,range(rank*16,N,128)):
   end=off+len(data[0])
   for tgt,v in zip(result,data):tgt[off:end].copy_(v)
   off=end
 assert off==n
 order=np.load(A/f'order_{rank}.npy')
 assert order.shape==(9696,32) and ((order//16)%8==rank).all()
 local=(order//128)*16+order%16
 assert np.bincount(local.flatten()).min()>=24 and local.max()==n-1
 return (*result,torch.tensor(local,device='cuda'))
def fit(rank):
 check=json.loads((R/'COMPLETE.json').read_text())
 assert check['valid'] and check['eligible']==N and check['candidates']==25*N and check['failed']==0
 assert not (R/'heads.pt').exists()
 start=monotonic();x,e,p,y,c,w,order=gather(rank)
 torch.manual_seed(42)
 model=DDP(Experiment().cuda(),device_ids=[rank],static_graph=True,gradient_as_bucket_view=True)
 opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01,fused=True)
 sched=torch.optim.lr_scheduler.OneCycleLR(opt,.0003,total_steps=STEPS,pct_start=.05,cycle_momentum=False)
 totals=torch.zeros(4,4,device='cuda');curves=[];steps=STEPS//24
 for i,ix in enumerate(order):
  opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.bfloat16):a,b,h,g=model(x[ix],e[ix],p[ix])
  target=gain_targets(y[ix])
  aa,bb=[losses(z,y[ix],c[ix],w[ix]) for z in (a,b)]
  hh,gg=[F.binary_cross_entropy_with_logits(z,target,reduction='none').mean((0,1)) for z in (h,g)]
  loss=aa[0]+bb[0]+.2*(aa[1]+bb[1])+.5*(bb[2]+bb[3])+hh.mean()+gg.mean()
  loss.backward()
  # Each of the three independent objectives has a separate clipping bound.
  for sub in [(model.module.flat,model.module.structured),(model.module.relative,),(model.module.blind,)]:
   nn.utils.clip_grad_norm_([p for net in sub for p in net.parameters()],1.)
  opt.step();sched.step()
  totals+=torch.stack([aa,bb,hh,gg]).detach()
  if (i+1)%steps==0:
   dist.all_reduce(totals);assert torch.isfinite(totals).all()
   if not rank:
    curves.append(dict(step=i+1,means=(totals/(8*steps)).tolist(),seconds=monotonic()-start))
    print(curves[-1],flush=True)
   totals.zero_()
 dist.barrier()
 if not rank:
  torch.save(dict(state=model.module.state_dict(),config=CONFIG),R/'heads.tmp')
  (R/'heads.tmp').replace(R/'heads.pt')
  receipt=dict(config=CONFIG,elapsed=monotonic()-start,curves=curves,draws=STEPS*256,order=str(A/'order_{rank}.npy'))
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
  with np.load(A/'warps'/path.name) as bank:
   assert bank['tokens'].tolist()==toks and set(bank.files)=={'tokens','logs','warps'}
   p=torch.tensor(bank['warps'],device='cuda')
   data=dict(tokens=toks,logs=bank['logs'])
  z=m(x.cuda(),e.cuda(),p)
  assert all(torch.isfinite(u).all() for u in z)
  idx=torch.arange(len(toks),device='cuda')
  for k,v in choices(*z).items():
   data[k]=p[idx,v].cpu().numpy();data[k+'_choice']=v.cpu().numpy()
  for k,v in zip(CONFIG['variants'],z):data[k+'_scores']=v.sigmoid().cpu().numpy()
  with path.with_suffix('.tmp').open('wb') as fp:np.savez(fp,**data)
  path.with_suffix('.tmp').replace(path)
if __name__=='__main__':
 if 'merge' in sys.argv:
  assert (R/'fit_receipt.json').exists() and len(list((R/'pred').glob('*.npz')))==1519
  rec=[json.loads((R/f'replay_{j}.json').read_text()) for j in range(8)]
  n=sum(a['identical'] for a in rec);assert len(set(t for a in rec for t in a['tokens']))==n==242
  (R/'replay.json').write_text(json.dumps(dict(equal=n,device='GPU',batches=31,mode='guard')))
  (R/'predicted.json').write_text(json.dumps(dict(scenes=12146,blocks=1519,checkpoint=str(R/'heads.pt'),config=CONFIG)))
 else:
  rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);assert int(os.environ['WORLD_SIZE'])==8
  torch.backends.cuda.matmul.allow_tf32=False
  dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
  if (R/'fit_receipt.json').exists():
   model=Experiment().cuda();model.load_state_dict(torch.load(R/'heads.pt',weights_only=True,map_location='cpu')['state'],strict=True)
  else:model=fit(rank)
  infer(rank,model);dist.barrier();dist.destroy_process_group()
  import replay_guard
  replay_guard.check()
