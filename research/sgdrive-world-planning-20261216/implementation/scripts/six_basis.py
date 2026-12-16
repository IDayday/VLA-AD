import numpy as np
def banks(p):
 x=p[:,:,:,:2].reshape(len(p),64,16).astype(np.float64)
 fixed=np.broadcast_to(np.linspace(0,63,6).round().astype(int),(len(p),6))
 ix=((x-x.mean(1,keepdims=True))**2).sum(-1).argmin(-1)
 a=np.arange(len(x));dist=np.full(x.shape[:2],np.inf);sel=[]
 for _ in range(6):
  sel.append(ix)
  dist=np.minimum(dist,((x-x[a,ix,None])**2).sum(-1));dist[a,ix]=-1
  ix=dist.argmax(-1)
 return np.stack([fixed,np.stack(sel,axis=1)],axis=1)
