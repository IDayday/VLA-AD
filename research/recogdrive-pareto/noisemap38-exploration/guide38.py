"""Bounded importance correction for a pilot-conditioned half-space proposal."""
import numpy as np
GUIDED = ("C16","C17")

def coins(keys, width):
    """Separate stream fixed before the innovations. Cosine control gets the same coin."""
    p,axis = [],[]
    for k in keys:
        rng = np.random.default_rng([381665,int(k)])
        p.append(rng.random(width)<.75)
        u = rng.standard_normal((width,8,3))
        axis.append(u/np.linalg.norm(u,axis=(1,2),keepdims=True))
    return np.stack(p),np.stack(axis).astype("f")

def tilt(u,d,preferred,valid):
    """Direction fixed by the parent, independent of u. All args have a flat batch axis."""
    import torch
    d = d.detach()
    d = d/d.flatten(1).norm(dim=1).clamp_min(1e-10)[:,None,None]
    v = (d*u).sum((1,2))
    move = valid & ((v>0)!=preferred)
    eps = u - 2*d*(move*v)[:,None,None]
    correction = torch.where(valid,torch.where(preferred,v.new_tensor(2./3.),v.new_tensor(2.)),1.)
    return eps,correction

def sample_with_comfort(item):
    # No extra simulator call. Only the parent's first pass is augmented.
    from comfort38 import score_comfort
    s,_,a = score_comfort(*item)
    i = a["severity"].argmax(1)
    r = np.arange(len(s))
    return s, np.column_stack([i,a["peak"][r,i],a["sign"][r,i]])

def steer(arm,h,x,z,eps,parents,p):
    import torch
    from sharing import context,expanded,bind
    from physical36 import _step
    from comfort38 import proxy
    b = len(z)
    weight = np.ones((b,4))
    diag = np.zeros(6)
    if not p.suffix.any():
        return eps,weight,diag
    def arr(v,dtype=torch.float32):
        return torch.as_tensor(v,device=z.device,dtype=dtype)
    active = arr(p.suffix,torch.bool).flatten()
    idx = np.arange(b)[:,None]
    info = p.symptom[idx,p.parent].reshape(-1,3)
    c = expanded(context(h,x),4)
    v3,v4,v5 = parents.reshape(-1,6,8,3)[:,3:].unbind(1)
    with bind(z.flatten()):
        sigma = _step(h,c,v3,3).scale.detach()
        last = _step(h,c,v4,4)
        e5 = ((v5-last.loc)/last.scale).detach()
        with torch.enable_grad():
            delta = torch.zeros_like(v4,requires_grad=True)
            last = _step(h,c,v4+sigma*delta,4)
            clip = float(h.final_action_clip_value)
            decoded = h.denorm_odo((last.loc + last.scale*e5).clamp(-clip,clip)).reshape(-1,8,3)
            risk = proxy(decoded, arr(info[:,0],torch.long), arr(info[:,1]), arr(info[:,2]))
            grad, = torch.autograd.grad(-(active*risk).sum(),delta)
    norm = grad.flatten(1).norm(dim=1)
    if not torch.isfinite(norm).all().item():
        raise FloatingPointError("nonfinite direction")
    live = active & (norm>1.e-8)
    side,random = coins(p.keys,4)
    side = arr(side,torch.bool).flatten()
    d = grad if arm=="C16" else arr(random).reshape_as(grad)
    # The same dead-VJP fallback, computation and coin in both arms.
    u,w = tilt(eps[:,:,4].reshape_as(grad),d,side,live)
    eps = eps.clone()
    eps[:,:,4] = u.reshape(b,4,8,3)
    diag = torch.stack([active.sum().float(),live.sum().float(),(live&side).sum().float(),
                        w[live].sum(),w[live].square().sum(),norm[live].sum()]).cpu().numpy()
    return eps,w.reshape(b,4).cpu().numpy(),diag
