from intent_model import *
class Relative(Judge):
 def __init__(self):
  super().__init__()
  self.compare=nn.Sequential(nn.LayerNorm(384*3),nn.Linear(384*3,256),nn.SiLU(),nn.Linear(256,128),nn.SiLU(),nn.Linear(128,4))
  del self.readout
 def forward(self,x,e,p):
  vision=self.vis(x.float())+self.position
  dp=p-F.pad(p[:,:,:-1],(0,0,1,0))
  q=self.geom(torch.cat([p/self.scale,dp*8/self.scale],-1).flatten(2))
  ctx=self.motion(e/self.escale)[:,None]+vision[:,75:76]
  attended=self.att(q+ctx,vision,vision,need_weights=False)[0]
  h=torch.cat((attended,q,ctx.expand_as(q)),2)
  b=h[:,12:13].expand_as(h)
  return self.compare(torch.cat((h,b,h-b),-1)).float()
class Experiment(Pair):
 def __init__(self):
  super().__init__()
  self.relative=Relative()
  self.blind=copy.deepcopy(self.relative)
 def forward(self,x,e,p):
  a,b=super().forward(x,e,p)
  return a,b,self.relative(x,e,p),self.blind(torch.zeros_like(x),e,p)
def gain_targets(y):
 base=y[:,12:13];d=y-base
 return torch.stack([d.relu(),(-d).relu(),((base==0)&(y>0)).float(),((base>0)&(y==0)).float()],-1)
def relative_choice(z,penalty=False):
 s=z.sigmoid()
 delta=s[...,0]-s[...,1]
 if penalty:delta=delta-s[...,3]
 delta[:,12]=0
 best,k=delta.max(1)
 return torch.where(best>0,k,torch.full_like(k,12))
def choices(a,b,c,d):
 return {'flat':select(a,False),'constrained':select(b,True),'hierarchy':select(b,True,True),
    'gain':relative_choice(c),'guard':relative_choice(c,True),
    'blind_gain':relative_choice(d),'blind_guard':relative_choice(d,True)}
