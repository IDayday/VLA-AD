"""Drop-in selector. Deployed inputs are frozen student features and one SGDrive trajectory."""
from intent_model import Judge,encode_dict,expand,select
import torch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
class Live:
 def __init__(self,predict,choice='hierarchy'):
  self.predict=predict
  assert choice in ('flat','constrained','hierarchy')
  self.choice=choice
  # Keep DDIM streams unchanged when constructing an additional network.
  with torch.random.fork_rng(devices=[]):
   self.net=Judge()
  ck=torch.load(ROOT/'research_v2/heads.pt',map_location='cpu',weights_only=True)
  prefix='flat.' if choice=='flat' else 'structured.'
  self.net.load_state_dict({k[len(prefix):]:v for k,v in ck['state'].items() if k.startswith(prefix)},strict=True)
  self.net.cuda().eval()
 @torch.inference_mode()
 def __call__(self,agent,d,n):
  p=self.predict(agent,d,n)
  f=dict(d)
  for k in ('occ_hidden_state','dream_occ_hidden_state'):
   t=f[k];f[k]=t.float().reshape(len(t),5,5,5,5,1536).mean((2,4)).reshape(len(t),25,1536).bfloat16()
  x,e=encode_dict(f)
  proposals=expand(p.float().cpu()).to(p.device)
  z=self.net(x.bfloat16(),e,proposals)
  assert torch.isfinite(z).all()
  idx=select(z,self.choice!='flat',self.choice=='hierarchy')
  return proposals[torch.arange(len(p),device=p.device),idx]
