"""Navtrain-only teacher features. No model fitting. Index by exact overlapped observations."""
from pathlib import Path
import torch,numpy as np,os,json,time,fcntl
from concurrent.futures import ThreadPoolExecutor
Z=Path(__file__).resolve().parent;D=Z.parent
def main():
 if (Z/'source.json').exists():return
 tic=time.monotonic()
 with np.load(D/'research_v6/source.npz') as f:t,l,prev=[f[k] for k in ['tokens','logs','prev']]
 n=len(t);assert n==103288 and len(set(l))==1192
 ix=np.where(prev>=0)[0];assert len(ix)==len(set(prev[ix]))==85273
 nxt=np.full(n,-1);nxt[prev[ix]]=ix
 dest=np.arange(n)
 for _ in range(4):dest=np.where(dest>=0,nxt[dest],-1)
 valid=dest>=0;assert (l[valid]==l[dest[valid]]).all()
 def block(i):
  d=torch.load(D/'research_v21/navtrain'/f'{i:06}.pt',weights_only=True,map_location='cpu')
  assert d['tokens']==t[i:i+16].tolist() and d['logs']==l[i:i+16].tolist()
  a=d['features'][:,12:28].float().reshape(-1,2,2,2,2,2048).mean((2,4)).reshape(-1,4,2048)
  return torch.nn.functional.layer_norm(a,(2048,))@proj
 proj=torch.randn(2048,64,generator=torch.Generator().manual_seed(42))/2048**.5
 with ThreadPoolExecutor(10) as pool:
  a=torch.cat(list(pool.map(block,range(0,n,16)))).flatten(1)
 assert a.shape==(n,256) and torch.isfinite(a).all()
 v=(a[dest.clip(0)]-a)*torch.as_tensor(valid)[:,None]
 assert torch.isfinite(v).all()
 with (Z/'delta.tmp').open('wb') as f:np.savez(f,tokens=t,dest=dest,delta=v.numpy())
 (Z/'delta.tmp').replace(Z/'delta.npz')
 q=Z/'source.tmp';q.write_text(json.dumps(dict(scenes=n,pairs=int(valid.sum()),logs=len(set(l)),horizon=2,teacher='Navtrain only. Frozen camera F0 current minus source current after 4 steps, 4 quadrants and fixed Gaussian 64-d projection, seed 42',seconds=time.monotonic()-tic),indent=2));q.replace(Z/'source.json')
if __name__=='__main__':
 with (Z/'prep.lock').open('a') as fp:fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB);main()
