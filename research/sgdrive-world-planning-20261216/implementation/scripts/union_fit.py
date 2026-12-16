from matched_fit import *
from intent_labels import labels
Z=D/'research_v7'
def load_all(rank):
 x,e,p,y,c,w,order=gather(rank)
 m,g,d=labels()
 perm=np.load(A/'label_index.npy')
 ids=np.concatenate([perm[i:i+16] for i in range(rank*16,N,128)])
 train=[json.loads(l)['token'] for l in open(A/'train.jsonl')]
 assert len(ids)==len(x) and [m['tokens'][i] for i in ids]==[train[i] for j in range(rank*16,N,128) for i in range(j,min(j+16,N))]
 def join(k,r,scale=1):
  t=torch.as_tensor(d[k][ids],device='cuda').float()/scale
  assert t.size(1)==64 and torch.isfinite(t).all()
  return torch.cat([t,r],1)
 return x,e,join('candidate_trajectories',p),join('official_total',y),join('official_components',c),join('corners',w,4),order
def objective(z,y,c,w,cross):
 val=.5*(losses(z[:,:64],y[:,:64],c[:,:64],w[:,:64])+losses(z[:,64:],y[:,64:],c[:,64:],w[:,64:]))
 b,r,h,g=val.unbind()
 if cross:
  # Counteract the unequal pool sizes with equal prior mass.
  bias=(torch.arange(89,device=y.device)<64).float()*math.log(25/64)
  all_rank=-(F.softmax(y/.08+bias,dim=1)*F.log_softmax(z[...,0].sigmoid()/.08+bias,dim=1)).sum(1).mean()
  r=.5*(r+all_rank)
 return torch.stack([b,r,h,g])
def fit(rank):
 assert read_check() and not (Z/'heads.pt').exists()
 t=monotonic()
 x,e,p,y,c,w,order=load_all(rank)
 torch.manual_seed(42)
 model=DDP(Pair().cuda(),device_ids=[rank],static_graph=True)
 opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01,fused=True)
 sch=torch.optim.lr_scheduler.OneCycleLR(opt,.0003,total_steps=STEPS,pct_start=.05,cycle_momentum=False)
 curves=[];avg=torch.zeros((2,4),device='cuda')
 for i,ix in enumerate(order):
  opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.bfloat16):out=model(x[ix],e[ix],p[ix])
  z=torch.stack([objective(a,y[ix],c[ix],w[ix],j==1) for j,a in enumerate(out)])
  (z[:,0]+.2*z[:,1]+.5*z[:,2:].sum(1)).sum().backward()
  for net in [model.module.flat,model.module.structured]:nn.utils.clip_grad_norm_(net.parameters(),1.)
  opt.step();sch.step();avg+=z.detach()
  if (i+1)%404==0:
   dist.all_reduce(avg);assert torch.isfinite(avg).all()
   if not rank:
    curves.append(dict(step=i+1,seconds=monotonic()-t,means=(avg/(8*404)).tolist()))
    print(curves[-1],flush=True)
   avg.zero_()
 dist.barrier()
 if not rank:
  cfg=dict(CFG,variants=['within','across'],k=89,source_sizes=[64,25],rank_fraction_across=[0.,.5],family_weights=[.5,.5])
  torch.save(dict(state=model.module.state_dict(),config=cfg),Z/'heads.tmp');(Z/'heads.tmp').replace(Z/'heads.pt')
  (Z/'fit_receipt.json').write_text(json.dumps(dict(config=cfg,elapsed=monotonic()-t,curves=curves,draws=STEPS*256),indent=2))
 dist.barrier()
 return model.module
def read_check():
 return json.loads((A/'labels.json').read_text())['valid_complete_labels']==6610432 and json.loads((R/'COMPLETE.json').read_text())['valid_complete_labels']==2582200
@torch.inference_mode()
def emit(rank,m):
 out=Z/'pred';out.mkdir(exist_ok=True);m.eval()
 for i in range(rank*8,12146,64):
  path=out/f'{i:05d}.npz'
  if path.exists():continue
  toks,x,e=load(i,False)
  with np.load(D/'navtest/pred'/path.name) as v,np.load(A/'warps'/path.name) as bank:
   assert v['tokens'].tolist()==toks==bank['tokens'].tolist()
   d=dict(tokens=toks,logs=v['logs']);noise=torch.tensor(v['rl_bank'],device='cuda');warp=torch.tensor(bank['warps'],device='cuda')
  assert torch.equal(warp[:,12],noise[:,0])
  for code,p in [('noise',noise),('warp',warp)]:
   for arm,z in zip(['within','across'],m(x.cuda(),e.cuda(),p)):
    assert torch.isfinite(z).all()
    key=code+'_'+arm
    k=select(z,True,False)
    d[key]=p[torch.arange(len(k),device='cuda'),k].cpu().numpy()
    d[key+'_choice']=k.cpu().numpy()
  with path.with_suffix('.tmp').open('wb') as fp:np.savez(fp,**d)
  path.with_suffix('.tmp').replace(path)
if __name__=='__main__':
 if 'merge' in sys.argv:
  assert (Z/'fit_receipt.json').exists() and len(list((Z/'pred').glob('*.npz')))==1519
  (Z/'predicted.json').write_text(json.dumps(dict(scenes=12146,blocks=1519,checkpoint=str(Z/'heads.pt'))))
 else:
  rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);assert int(os.environ['WORLD_SIZE'])==8
  torch.backends.cuda.matmul.allow_tf32=False;dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
  if (Z/'fit_receipt.json').exists():
   m=Pair().cuda();m.load_state_dict(torch.load(Z/'heads.pt',map_location='cpu',weights_only=True)['state'])
  else:m=fit(rank)
  emit(rank,m);dist.destroy_process_group()
