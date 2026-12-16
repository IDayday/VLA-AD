"""Relative improvement model. Keep SGDrive if no alternative has positive risk-adjusted gain."""
import torch
from deploy_intent import ROOT,encode_dict,expand
from matched_model import Relative,relative_choice
class Live:
 def __init__(self,predict):
  self.predict=predict
  with torch.random.fork_rng(devices=[]):self.net=Relative()
  ck=torch.load(ROOT/'research_v3/heads.pt',map_location='cpu',weights_only=True)
  self.net.load_state_dict({k[9:]:v for k,v in ck['state'].items() if k.startswith('relative.')},strict=True)
  self.net.cuda().eval()
 @torch.inference_mode()
 def __call__(self,agent,d,n):
  p=self.predict(agent,d,n);f=dict(d)
  for k in ('occ_hidden_state','dream_occ_hidden_state'):
   t=f[k];f[k]=t.float().reshape(len(t),5,5,5,5,1536).mean((2,4)).reshape(len(t),25,1536).bfloat16()
  x,e=encode_dict(f)
  proposals=expand(p.float().cpu()).to(p.device)
  z=self.net(x.bfloat16(),e,proposals)
  assert torch.isfinite(z).all()
  idx=relative_choice(z,True)
  return proposals[torch.arange(len(p),device=p.device),idx]
