"""Two matched 0.5-second compatibility heads. Past input is the issued trajectory and its original ego measurements."""
import sys
from collections import deque
import numpy as np
from late_live import Live as Base,torch,D,encode_dict
from compat_fit import Both,vector,CFG
sys.path.insert(0,str(D/'navtest'))
from profile_plan import profile

class Temporal:
 def __init__(self,which):
  assert which in (0,1)
  self.which=which
  with torch.random.fork_rng(devices=[]):
   self.head=Both()
   ck=torch.load(D/'research_v26/heads.pt',map_location='cpu',weights_only=True)
   assert ck['config']==CFG
   self.head.load_state_dict(ck['state'])
   self.head=self.head.cuda().eval()
  self.reset()
 def reset(self):
  self.prev=deque(maxlen=2)
 @torch.inference_mode()
 def decide(self,p,e,s):
  assert p.shape==(1,6,8,3) and e.shape==(1,4) and s.shape==(1,6)
  a=np.stack([profile(q,q)[0] for q in p[0].float().cpu().numpy()])
  v=torch.from_numpy(a).to(p.device)[None]
  assert torch.equal(v[:,:,-1],p[:,:,-1])
  # Both banks share the same pointwise head. Keep raw timing as bank zero.
  x=vector(torch.stack([p.float(),v],1),e.float())
  probs=None
  if len(self.prev)==2:
   # Only the selected plan is kept. Predictions across the old axis are identical.
   probs=self.head(x,self.prev[0].expand(-1,-1,6,-1))[0,self.which,1,0].sigmoid()
   score=s[0]*(7.+probs)/8.
  else:score=s[0]
  idx=score.argmax().item()
  self.prev.append(x[:,:,idx:idx+1].clone())
  return v[:,idx],idx,probs

class Live(Base):
 def __init__(self,which):
  super().__init__()
  self.filter=Temporal(which)
 def reset(self):self.filter.reset()
 def pick(self,d,raw):
  f=dict(d)
  for k in ('occ_hidden_state','dream_occ_hidden_state'):
   t=f[k];f[k]=t.cpu().float().reshape(len(t),5,5,5,5,1536).mean((2,4)).reshape(len(t),25,1536).bfloat16().to(raw.device)
  x,e=encode_dict(f)
  _,s,p=self.choose(self.get(),x.bfloat16(),e,raw)
  q,idx,probs=self.filter.decide(p,d['status_feature'][:,4:8],s)
  print('temporal',idx,int(s.argmax()),None if probs is None else float(probs[idx]),flush=True)
  return q
