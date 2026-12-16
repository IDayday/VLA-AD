import numpy as np
def positions(p,d):
 out=np.empty((*d.shape,3),dtype=np.float32)
 for i,(row,lengths) in enumerate(zip(p,d)):
  r=np.vstack([np.zeros((1,3)),row]);r[:,2]=np.unwrap(r[:,2])
  arc=np.r_[0.,np.linalg.norm(np.diff(r[:,:2],axis=0),axis=1).cumsum()]
  s=lengths.astype(float).cumsum(-1)
  assert np.abs(s[:,-1]-arc[-1]).max()<1.e-4
  a,j=np.unique(arc,return_index=True)
  y=np.stack([np.interp(s,a,r[j,k]) for k in range(3)],-1)
  y[...,2]=np.arctan2(np.sin(y[...,2]),np.cos(y[...,2]))
  out[i]=y;out[i,:,-1]=row[-1]
 return out
