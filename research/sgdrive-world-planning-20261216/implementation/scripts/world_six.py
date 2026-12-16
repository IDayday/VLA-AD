from w4s_reference import *
from six_basis import banks
Z=D/'research_v30'
R=D/'research_v23'
weights=dict(noc=10,dac=13,ddc=6,ttc=14,ep=15,comfort=2.1)
@torch.inference_mode()
def run(rank):
 tic=time.monotonic();torch.manual_seed(42);torch.backends.cuda.matmul.allow_tf32=False
 m=model().cuda().eval()
 for k,w in weights.items():setattr(m._config,k,w)
 assert json.loads((R/'inputs.json').read_text())['scenes']==12146
 obs=list(map(json.loads,open(R/'observations.jsonl')))
 mean=torch.tensor([.485,.456,.406],device='cuda')[:,None,None]
 std=torch.tensor([.229,.224,.225],device='cuda')[:,None,None]
 sf=[];handle=m.image_backbone.register_forward_hook(lambda mo,args,out:sf.append(out))
 n=0;highest=0.
 def prep(i):
  return i,[pool.submit(view,p) for r in obs[i:i+8] for p in r['images']]
 with ThreadPoolExecutor(8) as pool:
  starts=iter([i for i in range(rank*8,len(obs),64) if not (Z/'pred'/f'{i:05}.npz').exists()])
  pending=[prep(i) for _,i in zip(range(2),starts)]
  while pending:
   i,work=pending.pop(0);name=f'{i:05}.npz';path=Z/'pred'/name;rows=obs[i:i+8]
   t=[r["token"] for r in rows];l=[r["log"] for r in rows]
   ego=torch.tensor([r['ego'] for r in rows],device='cuda').float()[:,None]
   img=torch.stack([q.result() for q in work]).view(len(t),4,3,672,1148).cuda()
   nxt=next(starts,None)
   if nxt is not None:pending.append(prep(nxt))
   img=(img.float()/255.-mean)/std
   z=m(dict(ego_status=ego,image=img));p=z['proposals']
   assert len(sf)==1 and p.shape==(len(t),64,8,3) and torch.isfinite(p).all()
   features=sf.pop();state=m.hist_encoding(ego[:,0])[:,None]
   replay=score(m,features,state,p)
   assert torch.allclose(replay,z['pdm_score'],rtol=1e-6,atol=1e-6) and torch.equal(z['trajectory'],p[torch.arange(len(t)),replay.argmax(1)])
   highest=max(highest,float((replay-z['pdm_score']).abs().max()))
   with np.load(R/'pred'/name) as f:
    assert f['tokens'].tolist()==t and np.array_equal(p.cpu().numpy(),f['poses'])
   with np.load(D/'research_v25/pred'/name) as f:
    assert f['tokens'].tolist()==t
    q=torch.tensor(f['poses'][:,:6],device='cuda')
    orig=f['scores'][:,1,:6]
   reverse=score(m,features,state,q)
   with np.load(D/'research_v28/pred'/name) as a:
    assert a['tokens'].tolist()==t and a['logs'].tolist()==l
    for mat,k in [(replay,'official'),(reverse,'reverse')]:
     val=mat.cpu().numpy()
     assert np.allclose(val,a[k],rtol=1e-5,atol=1e-5) and np.array_equal(val.argmax(1),a[k].argmax(1))
   ix=banks(p.cpu().numpy());ar=torch.arange(len(t),device='cuda')[:,None]
   sub=torch.stack([score(m,features,state,p[ar,torch.as_tensor(y,device='cuda')]) for y in ix.transpose(1,0,2)],1)
   assert sub.shape==(len(t),2,6) and torch.isfinite(sub).all()
   with path.with_suffix('.tmp').open('wb') as fp:np.savez(fp,tokens=t,logs=l,ix=ix,sub=sub.cpu().numpy())
   path.with_suffix('.tmp').replace(path);n+=len(t)
   if n%128==0:print(rank,n,round(time.monotonic()-tic,2),flush=True)
 handle.remove()
 (Z/f'rank_{rank}.json').write_text(json.dumps(dict(scenes=n,rank=rank,seconds=time.monotonic()-tic,max_replay_error=highest,peak_mib=torch.cuda.max_memory_allocated()/2**20)))
if __name__=='__main__':
 if 'merge' in sys.argv:
  assert len(list((Z/'pred').glob('*.npz')))==1519
  (Z/'predicted.json').write_text(json.dumps(dict(scenes=12146,selection=weights,arms=['fixed6','spread6','context6'],weights='w4s_navsim_ep23.ckpt',training=False)))
 else:
  rank=int(os.environ['LOCAL_RANK']);assert int(os.environ['WORLD_SIZE'])==8
  torch.cuda.set_device(rank);run(rank)
