"""World4Scorer authored planner, eval only. Use local files and strict load."""
import os,sys,json,time
from pathlib import Path
D=Path(__file__).resolve().parents[1];W=D/'references/World4Scorer';Z=D/'research_v23'
sys.path.insert(0,str(W))
import torch
import numpy as np
from omegaconf import OmegaConf
from navsim.agents.drivoR.drivor_model import DrivoRModel
def model():
 assert Path(sys.modules[DrivoRModel.__module__].__file__).resolve()==W/'navsim/agents/drivoR/drivor_model.py'
 ck=torch.load(D/'references/w4s_assets/w4s_navsim_ep23.ckpt',map_location='cpu',weights_only=True)
 cfg=OmegaConf.load(W/'navsim/planning/script/config/common/agent/drivoR.yaml').config
 cfg.long_trajectory_additional_poses=2
 cfg.image_backbone.model_weights=os.environ['DINOV2_WEIGHTS']
 assert Path(cfg.image_backbone.model_weights).stat().st_size==88245200
 net=DrivoRModel(cfg)
 a=ck['state_dict'];prefix='agent._drivor_model.'
 assert all(k.startswith(prefix) for k in a)
 net.load_state_dict({k[len(prefix):]:v for k,v in a.items()},strict=True)
 print('strict',len(a),'epoch',ck['epoch'],flush=True)
 return net.eval()
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from edge_fusion import Variants,evidence,load,utility
def view(path):
 with Image.open(path) as f:
  assert f.mode=='RGB'
  a=np.asarray(f.resize((1148,672)),dtype=np.uint8)
 return torch.from_numpy(a.copy()).permute(2,0,1)
def score(m,sf,e,p):
 cfg=m._config
 h=m.future_predictor(m.pos_embed(p.flatten(2)),sf)+e
 r=m.scorer(p,h)[0]
 return cfg.noc*r['no_at_fault_collisions'].sigmoid().log()+cfg.dac*r['drivable_area_compliance'].sigmoid().log()+cfg.ddc*r['driving_direction_compliance'].sigmoid().log()+(cfg.ttc*r['time_to_collision_within_bound'].sigmoid()+cfg.ep*r['ego_progress'].sigmoid()+cfg.comfort*r['comfort'].sigmoid()).log()
@torch.inference_mode()
def run(rank):
 tic=time.monotonic();torch.manual_seed(42);torch.backends.cuda.matmul.allow_tf32=False
 m=model().cuda().eval()
 other=Variants().cuda().eval()
 other.load_state_dict(torch.load(D/'research_v21/heads.pt',map_location='cpu',weights_only=True)['state'],strict=True)
 assert json.loads((Z/'inputs.json').read_text())['scenes']==12146
 obs=list(map(json.loads,open(Z/'observations.jsonl')))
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
   t,x,e=load(i,False);u,b,l=evidence(i,False)
   assert t==u==[r['token'] for r in rows] and l==[r['log'] for r in rows]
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
   with np.load(D/'research_v21/pred'/name) as a:
    assert a['tokens'].tolist()==t
    original=torch.tensor(a['poses'],device='cuda')
   v=torch.cat([score(m,features,state,q) for q in original.split([6,25,16],1)],1)
   x=x.cuda();b=b.cuda();e=e.cuda()
   transfer=[]
   for j,k in [(0,'sg'),(2,'edge')]:
    net=other.nets[j];ctx=net.scene(x,b,k)[1]
    transfer.append(utility(net.decode(ctx,e,p)))
   scores=torch.stack([replay,*transfer],1)
   assert scores.isfinite().all() and v.isfinite().all()
   with path.with_suffix('.tmp').open('wb') as fp:np.savez(fp,tokens=t,logs=l,poses=p.cpu().numpy(),scores=scores.cpu().numpy(),reverse=v.cpu().numpy())
   path.with_suffix('.tmp').replace(path);n+=len(t)
   if n%128==0:print(rank,n,round(time.monotonic()-tic,2),flush=True)
 handle.remove()
 (Z/f'rank_{rank}.json').write_text(json.dumps(dict(scenes=n,rank=rank,seconds=time.monotonic()-tic,max_replay_error=highest,peak_mib=torch.cuda.max_memory_allocated()/2**20)))
if __name__=='__main__':
 if 'merge' in sys.argv:
  assert len(list((Z/'pred').glob('*.npz')))==1519
  (Z/'predicted.json').write_text(json.dumps(dict(scenes=12146,arms=['w4s','sg','edge'],weights='w4s_navsim_ep23.ckpt',training=False)))
 else:
  rank=int(os.environ['LOCAL_RANK']);assert int(os.environ['WORLD_SIZE'])==8
  torch.cuda.set_device(rank);run(rank)
