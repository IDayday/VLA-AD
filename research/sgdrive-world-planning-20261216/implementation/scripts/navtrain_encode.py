"""Frozen SGDrive training representations. No benchmark examples."""
from run import *
from probe import goalhead
from functools import lru_cache
from pathlib import Path
R=D/'research_v2'
def pool_features(d):
 result={}
 for k,t in d.items():
  if k in ('occ_hidden_state','dream_occ_hidden_state'):
   t=t.reshape(len(t),5,5,5,5,1536).mean((2,4)).reshape(len(t),25,1536)
  if k.endswith('hidden_state'):t=t.bfloat16()
  result[k]=t.contiguous().cpu()
 return result
@torch.inference_mode()
def run():
 rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);torch.manual_seed(42);torch.set_num_threads(1)
 Agent,Builder=classes();model_rl=model(Agent,'rl');g=goalhead()
 builder=Builder(cache_hidden_state=True,model_type='internvl_wm',checkpoint_path=str(D/'weights/stage1'),device='cuda:'+str(rank),cache_mode=True)
 import navsim.agents.sgdrive.sgdrive_features as feats
 load=feats.load_image
 feats.load_image=lambda path,max_num:path if torch.is_tensor(path) else load(path,max_num=max_num)
 @lru_cache(48)
 def decode(p):return load(p,max_num=4).bfloat16()
 def prepare(r):
  return NS(cameras=[NS(cam_f0=NS(image=decode(x))) for x in r['images']],ego_statuses=[NS(**{k:np.asarray(v) for k,v in e.items()}) for e in r['ego_statuses']])
 start=time.monotonic()
 n=json.loads((R/'train.json').read_text())['eligible']
 assert n==103288
 gen=torch.Generator(device='cuda').manual_seed(42);noise=torch.randn((n,8,3),generator=gen,device='cuda')
 done=0
 with ThreadPoolExecutor(3) as workers,open(R/'train.jsonl') as fp:
  for i in range(0,n,16):
   lines=[next(fp) for _ in range(min(16,n-i))]
   if (i//16)%8!=rank: continue
   path=R/'train'/f'{i:06d}.pt'
   if path.exists():continue
   rows=list(map(json.loads,lines));fs=[]
   for obs in workers.map(prepare,rows):
    d=builder.compute_features(obs);d.pop('last_hidden_state',None)
    fs.append(d)
   d={k:torch.stack([f[k] for f in fs]).cuda() for k in fs[0]}
   gen.set_offset(10000000*(1+i//16));torch.cuda.set_rng_state(gen.get_state())
   p=predict(model_rl,d,noise[i:i+len(fs)])
   goal=g(d['gp_hidden_state']).squeeze(1)
   assert torch.isfinite(p).all() and torch.isfinite(goal).all()
   pack(dict(start=i,tokens=[r['token'] for r in rows],target=torch.tensor([r['target'] for r in rows],dtype=torch.float32),rl=p.cpu(),goal=goal.cpu(),features=pool_features(d)),path)
   done+=len(fs)
   print('frozen',rank,i,done,round(time.monotonic()-start,2),flush=True)
def check():
 expected=json.loads((R/'train.json').read_text())['eligible']
 tokens=[]
 for i in range(0,expected,16):
  b=torch.load(R/'train'/f'{i:06d}.pt',weights_only=True,mmap=True)
  assert b['start']==i and len(b['tokens'])==min(16,expected-i)
  tokens.extend(b['tokens'])
 assert len(tokens)==len(set(tokens))==expected
 assert tokens==[json.loads(r)['token'] for r in open(R/'train.jsonl')]
 (R/'encoded.json').write_text(json.dumps(dict(eligible=expected,unique=len(set(tokens)),finished=time.time(),stage='rl',compression='5x5 local average on 25x25 current and future occupancy; agent and goal unchanged')))
if __name__=='__main__':
 if 'merge' in sys.argv:check()
 else:run()
