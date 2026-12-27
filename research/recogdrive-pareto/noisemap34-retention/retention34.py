"""G1/G2 actor-only retention. D0 screens and estimates use disjoint tapes.
Lower bounds on group means, not a per-state guarantee. No deployment input."""
import numpy as np

GROUPS = ("cruise", "accelerate", "decelerate")
# Each group has two constraints: confirmed feasible motion, and that plus S>=.90.
TOL = np.array([.05, .08], dtype=float)
START, LIMIT, RATE, PERIOD = .05, .30, .10, 128
COLS = (2,3,4,5,6,7)


def motion(states):
    """Same speed thresholds as semantic._speed. No pose fallback in training.
    Last axis returns confirmed and known separately. Input [16,41,11].
    """
    x = np.asarray(states, dtype=np.float64)
    if x.ndim != 3 or x.shape[:2] != (16,41) or x.shape[2] < 5:
        raise ValueError("need 16 tracked 4 s / 10 Hz trajectories")
    v = np.linalg.norm(x[...,3:5], axis=-1)
    if not np.isfinite(v).all():
        raise FloatingPointError("nonfinite velocity")
    dv = np.median(v[:,-5:],1)-np.median(v[:,:5],1)
    lo,hi = np.quantile(v,[.1,.9],axis=1)
    z = np.repeat(np.arange(8),2)
    yes = ((z==1)&(lo>=2)&(np.abs(dv)<=1)&(hi-lo<=1.5) |
           (z==2)&(dv>=1.5) | (z==3)&(dv<=-1.5))
    no = ((z==1)&((lo<=1.5)|(np.abs(dv)>=1.5)|(hi-lo>=2)) |
          (z==2)&(dv<=1) | (z==3)&(dv>=-1))
    return np.stack((yes,yes|no),-1).astype(float)


def targets(y):
    """y[B,16,11] original nine fields, confirmed physical and decidability."""
    v = np.asarray(y)[:,2:8].reshape(-1,3,2,11)
    physical = (v[...,7]>.5)&(v[...,9]>.5)
    return np.stack((physical,physical&(v[...,0]>=.90)),axis=-1).astype(float)


def anchors(support, screen, independent):
    # Require independent offline multi-witness + D0 executing a distinct witness.
    support = np.asarray(support,dtype=bool)
    if support.shape != (len(screen),8):
        raise ValueError("support dimensions")
    z = np.arange(8)[None,:,None]
    s = np.asarray(screen).reshape(-1,8,2,11)
    hit = support & ((s[...,7]>.5)&(s[...,8]==z)).any(2)
    other = hit.sum(-1,keepdims=True)-hit[:,1:4].astype(int)>0
    good = targets(screen)
    active = (hit[:,1:4] & other & good[...,0].all(-1)
              & good[...,1].any(-1))
    return active,targets(independent).mean(2)


def actor_coeff(y, active, ref, scale, weights):
    """Detached coefficients. Uses D0 estimate as a fixed control variate.
    scale = N_train/N_g for exact group averaging. No same-batch dual feedback.
    """
    y = np.asarray(y)
    q = targets(y)
    mask = np.asarray(active,dtype=float)
    ref = np.asarray(ref,dtype=float)
    scale = np.asarray(scale,dtype=float)
    w = np.asarray(weights,dtype=float)
    n = max(1, int((scale>0).sum())*2)
    c = mask[...,None]*scale[None,:,None]*w[None,:,:]/(2*n)
    coef = ((q-ref[:,:,None,:])*c[:,:,None,:]).sum(-1)
    out = np.zeros(y.shape[:2],dtype=np.float64)
    out[:,2:8] = coef.reshape(len(y),6)
    # Per group sufficient statistics. No reduction across requests here.
    known = y[:,2:8,10].reshape(-1,3,2).sum(2)
    stats = np.column_stack((mask.sum(0), (mask*known).sum(0),
                            (ref*mask[...,None]).sum(0),
                            (q.mean(2)*mask[...,None]).sum(0)))
    return out,stats


class Dual:
    def __init__(self, arm):
        if arm not in ("G1","G2"):
            raise ValueError(arm)
        self.arm = arm
        self.weights = np.full((3,2),START)
        self.pending = np.zeros((3,6))
        self.steps = 0

    def advance(self, stats):
        self.pending += stats
        self.steps += 1
        if self.steps%PERIOD:
            return
        if self.arm=="G2":
            t = self.pending
            keep = t[:,0] > 0
            # No updates on absent groups. Use completed windows only.
            gap = (t[keep,2:4]-t[keep,4:6])/t[keep,:1]-TOL
            self.weights[keep] = np.clip(self.weights[keep]+RATE*gap,0,LIMIT)
        self.pending.fill(0)

    def state(self):
        return dict(arm=self.arm,steps=self.steps,weights=self.weights.tolist(),
                    pending=self.pending.tolist())

    def restore(self,d):
        if d["arm"]!=self.arm:
            raise ValueError("different training arm")
        self.weights[:] = d["weights"]
        self.pending[:] = d["pending"]
        self.steps=int(d["steps"])

