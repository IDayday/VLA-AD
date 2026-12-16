import numpy as np
arms=['imitation','feasible','quality','factorized']
def scores(p,world,pr,routes,width):
 assert pr.shape==(len(p),4,5) and np.isfinite(pr).all() and np.allclose(pr.sum(-1),1) and (pr>=0).all()
 kernels=[]
 for x in routes.astype(np.float64).transpose(1,0,2,3):
  lat=(p[...,1]-x[:,None,:,1])*np.cos(x[:,None,:,2])-(p[...,0]-x[:,None,:,0])*np.sin(x[:,None,:,2])
  kernels.append(1/(1+(lat**2).mean(-1)/width**2))
 return world[:,None].astype(float)+np.log(pr.astype(float)@np.stack(kernels,1))
