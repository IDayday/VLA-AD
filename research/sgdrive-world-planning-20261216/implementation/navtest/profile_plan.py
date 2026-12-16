from pathlib import Path
import numpy as np,json,time,sys
V=Path(__file__).resolve().parent
Z=V/'profile'
sys.path.insert(0,str(V.parent/'scripts'))
from retime import arc,blend
ARMS=['linear_speed','il_shape','il_distance']
def profile(p,il):
 x,s=arc(p);d=np.diff(s);_,u=arc(il)
 j=np.arange(8)-3.5
 slope=np.clip(j@d/(j@j),-d.mean()/3.5,d.mean()/3.5)
 q=np.cumsum(d.mean()+slope*j)
 g=u[1:]*(s[-1]/u[-1]) if u[-1]>1e-5 else s[1:]
 def sample(z):
  a,i=np.unique(s,return_index=True)
  y=np.stack([np.interp(z,a,x[i,k]) for k in range(3)],1)
  y[:,2]=np.arctan2(np.sin(y[:,2]),np.cos(y[:,2]))
  y[-1]=p[-1]
  return y
 return np.stack([sample(q),sample(g),blend(p,il)[0]]).astype(np.float32)
def main():
 if (Z/'sealed.json').exists():return
 tokens=[]
 for i in range(0,12146,8):
  key=f'{i:05}.npz';path=Z/'pred'/key
  with np.load(V/'pred'/key) as f:
   result=np.stack([profile(p,q) for p,q in zip(f['rl'],f['il'])])
   assert np.isfinite(result).all() and np.array_equal(result[:,:2,-1],np.repeat(f['rl'][:,None,-1],2,1))
   tokens.extend(f['tokens'].tolist())
   if not path.exists():
    with path.with_suffix('.tmp').open('wb') as fd:np.savez(fd,tokens=f['tokens'],logs=f['logs'],**dict(zip(ARMS,result.transpose(1,0,2,3))))
    path.with_suffix('.tmp').replace(path)
   with np.load(path) as b:assert all(np.array_equal(b[a],result[:,k]) for k,a in enumerate(ARMS))
 assert len(tokens)==len(set(tokens))==12146
 (Z/'sealed.json').write_text(json.dumps(dict(seed=42,scenes=12146,arms=ARMS,utc=time.time(),inputs=['stage3_rl.ckpt','stage2_h20_171.ckpt'])))
if __name__=='__main__':main()
