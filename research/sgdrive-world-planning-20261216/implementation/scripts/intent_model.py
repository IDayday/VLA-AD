"""Trajectory-specific assessment from SGDrive's current, agent, goal and forecast states."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import copy,math
KEYS=['occ_hidden_state','agent_hidden_state','gp_hidden_state','dream_occ_hidden_state','dream_agent_hidden_state']
def encode_dict(d):
 ts=[d[k] for k in KEYS]
 assert [x.shape[1] for x in ts]==[25,50,1,25,50]
 return torch.cat(ts,1),torch.cat([d['status_feature'],d['history_trajectory'].flatten(1)],1).float()
def expand(rl):
 """Return 5 lateral corridors x 5 progress variants, centre is the unmodified trajectory."""
 assert rl.ndim==3 and rl.shape[1:]==(8,3)
 x=rl[...,:2];h=rl[...,2];t=torch.arange(1,9,device=x.device,dtype=x.dtype)/8
 prev=F.pad(x[:,:-1],(0,0,1,0));dist=(x-prev).norm(dim=-1)
 # Smooth change in cumulative distance, limited by nonnegative motion.
 u=t.square()*(3-2*t)
 lateral=rl.new_tensor([-3.4,-1.3,0,1.3,3.4])[None,:,None,None]
 extra=rl.new_tensor([-6.,-2.,0.,2.,5.])[None,None,:,None]
 seg=dist[:,None,None,:]+extra*torch.diff(u,prepend=u.new_zeros(1))
 seg=seg.clamp(min=0)
 length=seg.cumsum(-1)
 arc=dist.cumsum(-1)
 # Interpolate planar path, extrapolate only along terminal heading.
 lut=F.pad(arc,(1,0));pts=F.pad(x,(0,0,1,0));ang=F.pad(h,(1,0))
 j=(length[...,None]>arc[:,None,None,None,:]).sum(-1).clamp_max(7)
 ix=torch.arange(len(rl),device=rl.device)[:,None,None,None]
 ratio=((length-lut[ix,j])/(lut[ix,j+1]-lut[ix,j]).clamp_min(1e-5)).clamp(0,1)
 q=pts[ix,j]+ratio[...,None]*(pts[ix,j+1]-pts[ix,j])
 da=ang[ix,j+1]-ang[ix,j]
 a=ang[ix,j]+ratio*torch.atan2(da.sin(),da.cos())
 over=(length-arc[:,None,None,-1:]).clamp_min(0)
 tangent=torch.stack([a.cos(),a.sin()],-1)
 q=q+tangent*over[...,None]
 # Offsets vanish at rest. Arc parameterization avoids lateral jumps while stopped.
 u2=(length/length[...,-1:].clamp_min(8.)).clamp(0,1)
 shift=lateral*u2.square()*(3-2*u2)
 q=q+torch.stack([-a.sin(),a.cos()],-1)*shift[...,None]
 theta=a+torch.atan2(lateral*6*u2*(1-u2),length[...,-1:].clamp_min(8.))
 result=torch.cat([q,torch.atan2(theta.sin(),theta.cos())[...,None]],-1).flatten(1,2)
 result[:,12]=rl
 return result
class Judge(nn.Module):
 def __init__(self,width=128):
  super().__init__();w=width
  self.register_buffer('scale',torch.tensor([40.,12.,1.]))
  self.register_buffer('escale',torch.tensor([1.,1.,1.,1.,10.,2.,3.,3.]+[12.,3.,.5]*4))
  self.vis=nn.Sequential(nn.LayerNorm(1536),nn.Linear(1536,w))
  self.position=nn.Parameter(torch.randn(1,151,w)*.02)
  self.motion=nn.Sequential(nn.Linear(20,w),nn.SiLU(),nn.Linear(w,w))
  self.geom=nn.Sequential(nn.Linear(48,w),nn.SiLU(),nn.Linear(w,w))
  self.att=nn.MultiheadAttention(w,4,batch_first=True)
  self.readout=nn.Sequential(nn.LayerNorm(3*w),nn.Linear(3*w,2*w),nn.SiLU(),nn.Linear(2*w,w),nn.SiLU(),nn.Linear(w,15))
 def forward(self,x,e,p):
  vision=self.vis(x.float())+self.position
  # Relative action and absolute geometry are available for arbitrary candidate sets.
  dp=p-F.pad(p[:,:,:-1],(0,0,1,0))
  q=self.geom(torch.cat([p/self.scale,dp*8/self.scale],-1).flatten(2))
  ctx=self.motion(e/self.escale)[:,None]+vision[:,75:76]
  attended=self.att(q+ctx,vision,vision,need_weights=False)[0]
  return self.readout(torch.cat((attended,q,ctx.expand_as(q)),2)).float()
def losses(z,y,comp,corners):
 # Shared utility and relative preference. Auxiliary targets have independent sources.
 bce=F.binary_cross_entropy_with_logits(z[...,0],y)
 rank=-(F.softmax(y/.08,dim=1)*F.log_softmax(z[...,0].sigmoid()/.08,dim=1)).sum(1).mean()
 aux=F.binary_cross_entropy_with_logits(z[...,1:7],comp)
 road=F.binary_cross_entropy_with_logits(z[...,7:],corners)
 return torch.stack([bce,rank,aux,road])
class Pair(nn.Module):
 def __init__(self):
  super().__init__()
  self.flat=Judge();self.structured=copy.deepcopy(self.flat)
 def forward(self,x,e,p):
  return self.flat(x,e,p),self.structured(x,e,p)
def select(z,structured,group=False):
 s=z.sigmoid();u=s[...,0]
 if structured:
  # Unit-level feasibility uses separate nominal and executed evidence. Corner margin over time.
  safe=s[...,1:5].prod(-1)
  geom=s[...,7:].amin(-1)
  u=u*(safe*geom).clamp_min(1e-6).sqrt()
 if not group:return u.argmax(1)
 y=u.view(-1,5,5)
 # Prefer corridors with more than one acceptable pace.
 c=y.topk(2,dim=2).values.mean(2).argmax(1)
 b=torch.arange(len(c),device=c.device)
 return c*5+y[b,c].argmax(1)
