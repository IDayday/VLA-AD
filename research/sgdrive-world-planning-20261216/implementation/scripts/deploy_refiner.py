"""Deploy frozen reward proposals and the two original critics. No evaluation input."""
from refiner_fit import Refiner,Z,torch,utility,judge,expand,encode_dict
ROOT=Z.parent
class Live:
 def __init__(self,predict):
  self.predict=predict
  with torch.random.fork_rng(devices=[]):
   ck=torch.load(Z/'heads.pt',map_location='cpu',weights_only=True)
   assert ck['config']['variants']==['imitate','reward'] and ck['config']['steps']==9696
   self.net=Refiner()
   self.net.load_state_dict({k[7:]:v for k,v in ck['state'].items() if k.startswith('nets.1.')},strict=True)
   self.net.cuda().eval()
   self.critics=[judge('research_v7','flat.'),judge('research_v2','structured.')]
 @torch.inference_mode()
 def choose(self,d,raw):
  f=dict(d)
  for k in ('occ_hidden_state','dream_occ_hidden_state'):
   t=f[k];f[k]=t.cpu().float().reshape(len(t),5,5,5,5,1536).mean((2,4)).reshape(len(t),25,1536).bfloat16().to(raw.device)
  x,e=encode_dict(f);x=x.bfloat16();raw=raw.float()
  full=expand(raw.cpu()).to(raw.device)
  raw=full[:,12]
  prior=full[:,[2,7,12,17,22]]
  generated=self.net(x,e,raw,prior)
  p=torch.cat([raw[:,None],generated],1)
  # Keep scorer input shape identical to frozen 11-way audit for exact GPU reduction order.
  probe=torch.cat([raw[:,None],generated,generated],1)
  u=torch.stack([utility(net(x,e,probe)) for net in self.critics],-1)
  gain=(u[:,[0,6,7,8,9,10]]-u[:,:1]).amin(-1)
  assert torch.isfinite(gain).all() and torch.isfinite(p).all()
  k=gain.argmax(1)
  return p[torch.arange(len(k),device=k.device),k],k
 @torch.inference_mode()
 def __call__(self,agent,d,n):
  return self.choose(d,self.predict(agent,d,n))[0]
