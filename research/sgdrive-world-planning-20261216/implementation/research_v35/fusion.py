import numpy as np
arms=['sg_value','edge_value','sg_intent','prior_intent']
def prior(p,q,width):
 x=q.astype(np.float64)
 lat=(p[...,1]-x[:,None,:,1])*np.cos(x[:,None,:,2])-(p[...,0]-x[:,None,:,0])*np.sin(x[:,None,:,2])
 return -np.log1p((lat**2).mean(-1)/width**2)
def scores(p,world,pred,sg,ref,width):
 assert np.isfinite(pred).all() and (pred>0).all() and pred.max()<=1
 return world[:,None].astype(float)+np.concatenate([np.log(pred.astype(float)),np.stack([prior(p,x,width) for x in (sg,ref)],1)],axis=1)
