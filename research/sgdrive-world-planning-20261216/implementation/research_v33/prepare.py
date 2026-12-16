from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np,torch,time,json,fcntl
Z=Path(__file__).resolve().parent;D=Z.parent;N=103288
def get(i):
 with np.load(D/'research_v26/labels'/f'{i:06}.npz') as z:
  assert np.array_equal(z['tokens'],t[i:i+256])
  gt=[]
  for j in range(i,min(N,i+256),16):
   b=torch.load(D/'research_v2/train'/f'{j:06}.pt',map_location='cpu',weights_only=True)
   assert b['start']==j and b['tokens']==t[j:j+16].tolist()
   gt.append(b['target'].float().numpy())
  return z['plans'],z['initial'],z['valid'],np.concatenate(gt)
if __name__=='__main__':
 with (Z/'data.lock').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if not (Z/'ready.json').exists():
   tic=time.monotonic()
   with np.load(D/'research_v6/source.npz') as a:t,l,prev,ds=[a[k] for k in ('tokens','logs','prev','ds')]
   with ThreadPoolExecutor(10) as pool:p,e,m,g=[np.concatenate(v) for v in zip(*pool.map(get,range(0,N,256)))]
   ids=np.flatnonzero(m)
   assert len(t)==len(set(t))==N and len(ids)==85216 and np.array_equal(prev[ids],ids-1) and np.array_equal(l[ids],l[ids-1])
   assert np.isfinite(p).all() and np.isfinite(e).all() and np.isfinite(g).all() and np.array_equal(p[:,:6,-1],p[:,6:,-1])
   err=np.max(np.abs(np.linalg.norm(np.diff(g[...,:2],axis=1,prepend=np.zeros_like(g[:,:1,:2])),axis=-1)-ds))
   print('ds_error',err,flush=True)
   assert err<.01 and p.shape==(N,12,8,3) and g.shape==(N,8,3)
   with (Z/'train.tmp').open('wb') as h:np.savez(h,tokens=t,logs=l,p=p,e=e,m=m,g=g)
   (Z/'train.tmp').replace(Z/'train.npz')
   (Z/'ready.json').write_text(json.dumps(dict(rows=N,logs=len(set(l)),pairs=len(ids),seconds=time.monotonic()-tic,utc=time.time(),source='Navtrain V26 V15 V2',error=float(err))))
