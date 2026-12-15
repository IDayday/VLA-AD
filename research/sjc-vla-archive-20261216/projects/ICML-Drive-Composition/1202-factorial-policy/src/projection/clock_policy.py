"""Monotone, endpoint-preserving clock projection on the original policy's route."""
import numpy as np
from operators import compose


def retimed(plan, cumulative):
    proxy = np.zeros_like(plan, dtype=float)
    proxy[:,0] = cumulative
    return compose(plan,proxy)


def clock_bank(a,b,twist):
    b = np.asarray(b,dtype=float)
    d = np.linalg.norm(np.diff(np.vstack([np.zeros(2),b[:,:2]]),axis=0),axis=1)
    s = np.cumsum(d)
    L = s[-1]
    u = np.arange(1,len(s)+1,dtype=float)/len(s)
    B1 = 3*u*(1-u)**2
    B2 = 3*u**2*(1-u)
    speed = np.linalg.norm(np.asarray(twist)[:2])
    # Choose a feasible control polygon, keeping the initial derivative when possible.
    c1 = min(len(s)*.5*speed/3,L)
    def fit(first):
        first = np.clip(first,0,L)
        base = first*B1+L*u**3
        second = np.clip((s-base)@B2/(B2@B2),first,L)
        return retimed(b,base+second*B2)
    # For the control remove the observed initial condition, fit via monotone constrained LS.
    X = np.stack([B1,B2],axis=1)
    target = s-L*u**3
    c = np.linalg.lstsq(X,target,rcond=None)[0]
    choices = [(0.,np.clip(B2@target/(B2@B2),0,L)),
               (np.clip(B1@(target-L*B2)/(B1@B1),0,L),L)]
    diag = np.clip((B1+B2)@target/np.sum((B1+B2)**2),0,L)
    choices.append((diag,diag))
    if 0<=c[0]<=c[1]<=L:
        choices.append(c)
    best = min(choices,key=lambda z:np.linalg.norm(X@z-target))
    return {"aa":np.asarray(a), "bb":b,"anchored":fit(c1), "free_clock":retimed(b,X@best+L*u**3),
            "uniform":retimed(b,L*u), "constant_accel":retimed(b,(2*u*(1-u))*min(speed*len(s)*.5/2,L)+u*u*L)}
