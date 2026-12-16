"""Score-free inference with fixed SGDrive judges, paired random search and CEM."""
from intent_fit import *
Z=D/'research_v14'
arms=['base','projection','random','cem','random_consensus','cem_consensus']
def diff(x,x0):
 return torch.diff(x,dim=-1,prepend=x0[...,None].expand(*x.shape[:-1],1))/.5
def inverse(p,v):
 q=p[...,:2];d=(q-F.pad(q[...,:-1,:],(0,0,1,0))).norm(dim=-1)*2
 end=torch.cat([.5*(d[...,1:]+d[...,:-1]),d[...,-1:]],-1)
 yaw=p[...,2];change=diff(yaw,torch.zeros_like(v))*.5
 w=torch.atan2(change.sin(),change.cos())*2
 return torch.stack((diff(end,v),w),-1)
def generate(u,v):
 vel=(v[...,None]+.5*u[...,0].cumsum(-1)).clamp_min(0)
 m=.5*(vel+torch.cat((v[...,None].expand(*vel.shape[:-1],1),vel[...,:-1]),-1))
 bound=(m*.2).clamp_max(.95)
 w=torch.maximum(-bound,torch.minimum(u[...,1],bound))
 yaw=w.cumsum(-1)*.5
 h=yaw-w*.25
 p=torch.stack(((.5*m*h.cos()).cumsum(-1),(.5*m*h.sin()).cumsum(-1),torch.atan2(yaw.sin(),yaw.cos())),-1)
 return p,torch.stack((diff(vel,v),w),-1)
def cost(u,v,a0,w0):
 a=u[...,0];w=u[...,1]
 mid=v[...,None]+.5*a.cumsum(-1)-.25*a
 lat=mid*w
 j=diff(a,a0);latj=diff(lat,v*w0)
 penalties=[a/2.4,-a/4.05,lat.abs()/4.89,j.abs()/4.13,torch.hypot(j,latj)/8.37,w.abs()/.95,diff(w,w0).abs()/1.93]
 return (torch.stack(penalties)-1).relu().square().sum(0).mean(-1)
def utility(z):
 s=z.sigmoid()
 return s[...,0]*(s[...,1:5].prod(-1)*s[...,7:].amin(-1)).clamp_min(1e-6).sqrt()
def judge(folder,prefix):
 net=Judge()
 ck=torch.load(D/folder/'heads.pt',map_location='cpu',weights_only=True)
 assert ck['config']['steps']==9696
 net.load_state_dict({k[len(prefix):]:v for k,v in ck['state'].items() if k.startswith(prefix)},strict=True)
 return net.cuda().eval()
def search(models,x,e,bank,base,eps):
 v=e[:,4:5].clamp_min(0)
 a0=e[:,6:7]
 yaw=e[:,[16,19]];w0=torch.atan2((yaw[:,1:]-yaw[:,:1]).sin(),(yaw[:,1:]-yaw[:,:1]).cos())*2
 u=inverse(base[:,None],v)
 std=(.5*inverse(bank,v).std(1,keepdim=True,unbiased=False)).maximum(v.new_tensor([.1,.025]))
 anchor=cost(u,v,a0,w0)
 def both(p):return torch.stack([utility(m(x,e,p)) for m in models],-1)
 s0=both(base[:,None])
 # Four branches differ only in proposal refitting and how predicted gains combine.
 def assess(q):
  b,k,n=q.shape[:3]
  tr,act=generate(q.flatten(1,2),v)
  reg=.02*((act-u)/std).square().mean((-1,-2))
  delta=(both(tr)-s0).reshape(b,k,n,2)
  smooth=(cost(act,v,a0,w0)-anchor).reshape(b,k,n)
  improvement=torch.cat([delta[:,:2,:,0],delta[:,2:].amin(-1)],1)
  return improvement-reg.reshape(b,k,n)-smooth,tr.reshape(b,k,n,8,3),delta
 mu=u.expand(-1,4,-1,-1).clone();scale=std.expand_as(mu).clone();ranks=[];draws=[]
 def elite(z,score,count):
  idx=score.topk(count,dim=2).indices
  return z.gather(2,idx[...,None,None].expand(-1,-1,-1,8,2))
 for step in range(5):
  q=mu[:,:,None]+scale[:,:,None]*eps[:,step,None]
  score,_,_=assess(q)
  ranks.append(score[:,::2]);draws.append(q[:,::2])
  keep=elite(q,score,8)
  mu[:,1::2]=keep[:,1::2].mean(2)
  scale[:,1::2]=keep[:,1::2].std(2,unbiased=False)
 mu[:,::2]=elite(torch.cat(draws,2),torch.cat(ranks,2),40).mean(2)
 final,y,delta=assess(mu[:,:,None])
 accept=final[:,:,0]>0
 result=torch.where(accept[...,None,None],y[:,:,0],base[:,None])
 out=torch.cat([base[:,None],generate(u,v)[0],result],1)
 assert out.shape==(len(x),6,8,3) and torch.isfinite(out).all() and torch.isfinite(final).all()
 return dict(poses=out,accepted=accept,gains=delta[:,:,0],objective=final[:,:,0],anchor=s0[:,0])
@torch.inference_mode()
def run():
 rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);torch.manual_seed(42);torch.backends.cuda.matmul.allow_tf32=False
 assert int(os.environ['WORLD_SIZE'])==8
 models=[judge('research_v7','flat.'),judge('research_v2','structured.')]
 rng=torch.Generator(device='cuda').manual_seed(42);tic=monotonic()
 for i in range(rank*8,12146,64):
  dst=Z/'pred'/f'{i:05}.npz'
  if dst.exists():continue
  toks,x,e=load(i,False)
  with np.load(D/'navtest/pred'/dst.name) as p,np.load(D/'navtest/joint/pred'/dst.name) as a:
   assert p['tokens'].tolist()==a['tokens'].tolist()==toks
   b=torch.tensor(p['rl_bank'],device='cuda');base=torch.tensor(a['within_linear'],device='cuda')
   logs=p['logs']
  rng.set_offset(3*10**13+10**7*(1+i//8))
  eps=torch.randn((len(toks),5,64,8,2),device='cuda',generator=rng)
  out=search(models,x.cuda(),e.cuda(),b,base,eps)
  with dst.with_suffix('.tmp').open('wb') as f:np.savez(f,tokens=toks,logs=logs,arms=arms,**{k:t.cpu().numpy() for k,t in out.items()})
  dst.with_suffix('.tmp').replace(dst)
  if i//64%25==0:print(rank,i,monotonic()-tic,torch.cuda.max_memory_reserved()/2**20,flush=True)
if __name__=='__main__':
 if 'merge' in sys.argv:
  tokens=[]
  for i in range(0,12146,8):
   with np.load(Z/'pred'/f'{i:05}.npz') as f:
    assert f['arms'].tolist()==arms and f['poses'].shape==(len(f['tokens']),6,8,3)
    tokens+=f['tokens'].tolist()
  assert len(tokens)==len(set(tokens))==12146
  (Z/'predicted.json').write_text(json.dumps(dict(scenes=12146,arms=arms,seed=42,iterations=5,samples=64,elites=8,scorers=['research_v7.flat','research_v2.structured'])))
 else:run()
