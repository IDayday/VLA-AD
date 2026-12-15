"""Same-capacity linear policy heads with ordinary or paired cost-sensitive preference supervision."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp


@dataclass
class MotionHead:
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray

    def predict(self,x):
        norm=np.clip((x-self.mean)/self.scale,-8,8)
        return norm @ self.coef[:-1]+self.coef[-1]


def fit_head(x,delta,mode):
    n,worlds,dims=x.shape
    if worlds!=2:raise ValueError("Paired supervision needs two worlds")
    flat=x.reshape(-1,dims).astype(float)
    mean=flat.mean(0)
    scale=flat.std(0)
    scale=np.where(scale>1e-5,scale,1.)
    values=np.clip((x-mean)/scale,-8,8)
    values=np.concatenate((values,np.ones((n,2,1))),axis=2)
    if mode=="shuffled_logistic":
        perm=np.random.default_rng(4519).permutation(n)
        values=values.copy()
        delta=delta.copy()
        values[:,1]=values[perm,1]
        delta[:,1]=delta[perm,1]
    sign=np.where(delta>=0,1.,-1.)
    loss_weight=np.abs(delta)/100.
    def objective(coef):
        margin=sign*(values @ coef)
        losses=loss_weight*np.logaddexp(0.,-margin)
        per_logit=-sign*loss_weight*expit(-margin)
        if mode=="point_logistic":
            outer=np.full((n,2),0.5/n)
            obj=losses.mean()
        else:
            temperature=.12
            scaled=losses/temperature
            normalizer=logsumexp(scaled,axis=1,keepdims=True)
            outer=np.exp(scaled-normalizer)/n
            obj=temperature*(normalizer.mean()-np.log(2))
        penalty=.012
        grad=np.einsum("nw,nwd->d",per_logit*outer,values)
        grad[:-1]+=penalty*coef[:-1]
        return obj+0.5*penalty*(coef[:-1]@coef[:-1]),grad
    fitted=minimize(objective,np.zeros(dims+1),method="L-BFGS-B",jac=True,
                    options={"maxiter":250,"ftol":1e-10})
    if not fitted.success:
        raise RuntimeError(f"Linear temporal policy fit failed: {fitted.message}")
    return MotionHead(mean,scale,fitted.x)
