"""SGDrive reward proposals with the trained World4Scorer architecture. No labels at runtime."""
from front_live import Live as Front,torch,expand
from partition_fit import Z,D,Partition,utility,encode_dict
from refiner_fit import Refiner
class Live(Front):
 def __init__(self):
  super().__init__()
  del self.net
  with torch.random.fork_rng(devices=[]):
   for net,folder,idx,key in [(Refiner(),'research_v15',1,'reward'),(Partition('late'),'research_v25',1,'late')]:
    ck=torch.load(D/folder/'heads.pt',map_location='cpu',weights_only=True)
    assert ck['config']['variants'][idx]==key and ck['config']['steps']==9696
    net.load_state_dict({k[7:]:v for k,v in ck['state'].items() if k.startswith(f'nets.{idx}.')},strict=True)
    setattr(self,key,net.cuda().eval())
 @torch.inference_mode()
 def choose(self,a,x,e,raw):
  full=expand(raw.float().cpu()).to(raw.device)
  raw=full[:,12]
  pred=self.reward(x,e,raw,full[:,[2,7,12,17,22]])
  p=torch.cat([raw[:,None],pred],1)
  h,ego=self.late.scene(x,e,a.to(raw.device))
  scores=utility(self.late.read(h,ego,p))
  assert scores.shape==(len(p),6) and scores.isfinite().all() and p.isfinite().all()
  return p[torch.arange(len(p),device=p.device),scores.argmax(1)],scores,p
 def pick(self,d,raw):
  f=dict(d)
  for k in ('occ_hidden_state','dream_occ_hidden_state'):
   t=f[k];f[k]=t.cpu().float().reshape(len(t),5,5,5,5,1536).mean((2,4)).reshape(len(t),25,1536).bfloat16().to(raw.device)
  x,e=encode_dict(f)
  return self.choose(self.get(),x.bfloat16(),e,raw)[0]
