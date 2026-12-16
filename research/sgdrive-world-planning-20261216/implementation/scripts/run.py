from components import *
import json,sqlite3,time,numpy as np
from types import SimpleNamespace as NS
from functools import partial
from concurrent.futures import ThreadPoolExecutor
def data():
 c=sqlite3.connect('file:'+str(D.parent/'qwen_drive_64_wta_20261128/data/navhard_native_export/scenes.sqlite')+'?mode=ro',uri=True)
 rows=[json.loads(x[0]) for x in c.execute('select payload from scenes order by token')]
 assert len(rows)==len(set(r['token'] for r in rows))==5912
 return rows
def model(Agent,s):
 from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
 a=Agent(TrajectorySampling(time_horizon=4,interval_length=.5),vlm_path=str(D/'weights/stage1'),cache_mode=False,cache_hidden_state=True,vlm_type='internvl_wm',dit_type='small',vlm_size='small',sampling_method='ddim',grpo=False)
 w={k.removeprefix('agent.'):v for k,v in read_ckpt(s)['state_dict'].items() if 'old_policy.' not in k}
 print(s,a.load_state_dict(w,strict=True))
 return a.cuda().eval()
def predict(a,d,n):
 head=a.action_head
 fn=head.get_action
 head.get_action=partial(fn,init_actions=n)
 try:return a(d)['pred_traj']
 finally:head.get_action=fn
def pack(d,p):
 tmp=p.with_suffix('.tmp')
 torch.save(d,tmp);tmp.replace(p)
def noise():
 return torch.randn((5912,8,3),generator=torch.Generator(device='cuda').manual_seed(42),device='cuda')
def features(batch):
 return {k:t.cuda().float() for k,t in batch['features'].items()}
cache=D/'output/cache'
@torch.inference_mode()
def main():
 rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank)
 torch.manual_seed(42);torch.set_num_threads(1)
 Agent,Builder=classes()
 rows=data();cache.mkdir(exist_ok=True,parents=True)
 plans={s:model(Agent,s) for s in ['il','rl']}
 ns=noise()
 builder=Builder(cache_hidden_state=True,model_type='internvl_wm',checkpoint_path=str(D/'weights/stage1'),device='cuda:'+str(rank),cache_mode=True)
 import navsim.agents.sgdrive.sgdrive_features as feats
 load=feats.load_image
 feats.load_image=lambda path,max_num:path if torch.is_tensor(path) else load(path,max_num=max_num)
 def prepare(i):
  row=rows[i]
  images=[NS(cam_f0=NS(image=load(x['CAM_F0'],max_num=4).bfloat16())) for x in row['images']]
  return NS(cameras=images,ego_statuses=[NS(**{k:np.array(v) for k,v in e.items()}) for e in row['ego_statuses']])
 start=time.monotonic()
 with ThreadPoolExecutor(3) as pool:
  chunks=[(i, list(range(i,min(i+8,len(rows))))) for i in range(rank*8,len(rows),64) if not (cache/f'{i:05}.pt').exists()]
  jobs={}
  def submit(j):
   if j<len(chunks):jobs[j]=[pool.submit(prepare,i) for i in chunks[j][1]]
  submit(0)
  for j,(i,idx) in enumerate(chunks):
   submit(j+1);fs=[]
   for future in jobs.pop(j):
    d=builder.compute_features(future.result())
    d.pop('last_hidden_state',None)
    if not fs and not j:print(rank, {k:v.shape for k,v in d.items()})
    fs.append({k:(v.bfloat16() if k.endswith('hidden_state') else v) for k,v in d.items()})
   out={'idx':idx,'tokens':[rows[t]['token'] for t in idx],'features':{k:torch.stack([f[k] for f in fs]) for k in fs[0]}}
   for s,a in plans.items():
    p=predict(a,features(out),ns[idx]);assert p.shape==(len(idx),8,3) and torch.isfinite(p).all()
    out[s]=p.float().cpu()
   pack({k:v for k,v in out.items() if k!='features'},cache/f'{i:05}.pred')
   pack(out,cache/f'{i:05}.pt')
   print('saved',rank,i,j+1,len(chunks),round(time.monotonic()-start,2),flush=True)
def merge():
 rows=data();tokens=[r['token'] for r in rows];d={'il':[],'rl':[]}
 for i in range(0,len(rows),8):
  side=cache/f'{i:05}.pred'
  b=torch.load(side if side.exists() else cache/f'{i:05}.pt',weights_only=True,mmap=True)
  assert b['tokens']==tokens[i:i+8]
  for s in d:d[s].append(b[s])
 for s,v in d.items():
  p=D/'output'/s;p.mkdir(exist_ok=True)
  np.savez(p/'predictions.npz',tokens=tokens,poses=torch.cat(v).numpy())
if __name__=='__main__':
 if 'merge' in sys.argv:merge()
 else:main()
