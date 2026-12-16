import numpy as np
def arc(p):
 x=np.vstack([np.zeros((1,3)),p]);x[:,2]=np.unwrap(x[:,2])
 return x,np.r_[0,np.cumsum(np.linalg.norm(np.diff(x[:,:2],axis=0),axis=-1))]
def blend(path,speed):
 p,l=arc(path);_,s=arc(speed);s=s[1:]
 # For repeated arc lengths, keep initial orientation at rest.
 unique,i=np.unique(l,return_index=True)
 q=np.stack([np.interp(s,unique,p[i,j]) for j in range(3)],axis=1)
 ext=np.maximum(0,s-l[-1])
 q[:,:2]+=ext[:,None]*np.array([np.cos(p[-1,2]),np.sin(p[-1,2])])
 q[:,2]=np.arctan2(np.sin(q[:,2]),np.cos(q[:,2]))
 return q,ext[-1]
