"""Finite-budget directional identification in a controlled binary experiment.

This is an analytically specified experiment, not a rollout of any driving policy.
"""
import json
import math
from statistics import NormalDist
import numpy as np

from reanalyse import gaussian_upper


def kl_sign(a):
    if not 0 <= a <= 1:
        raise ValueError("alpha outside [0,1]")
    if a == 1:
        return math.log(2)
    return .5*((1+a)*math.log1p(a)+(1-a)*math.log1p(-a))


def resolution(k, rho, target=.8):
    if k < 2 or int(k) != k or rho < 0 or not 0 < target < 1:
        raise ValueError("invalid resolution request")
    f = NormalDist()
    return dict(k=k, rho=rho, max_worst=round(gaussian_upper(1/k, rho), 7),
                required_rho=round(.5*max(0, f.inv_cdf(target)-f.inv_cdf(1/k))**2, 7))


def pair_probs(p, beta, omega, sign):
    if not (0 < 2*beta <= omega <= 2*min(p,1-p) and sign in (-1,1)):
        raise ValueError("invalid binary coupling")
    return np.array([omega/2+beta*sign, omega/2-beta*sign, p-omega/2, 1-p-omega/2])


def simulate(p, beta, omega, dim, n, repeats, seed):
    """Exact sufficient-statistic sampler. Ties count fractionally.

    For M discordances the correct signed votes are M iid ±1 with positive
    probability 1/2+beta/omega. Wrong coordinates each have M fair votes.
    This integrates out the independent random signs of the input Gaussian.
    """
    pair_probs(p, beta, omega, 1)
    rng = np.random.default_rng(seed)
    m = rng.binomial(n, omega, size=repeats)
    correct = rng.binomial(m, .5+beta/omega)
    bad = rng.binomial(m[:, None], .5, size=(repeats, dim-1))
    win = (bad.max(axis=1) <= correct) / (1+(bad == correct[:, None]).sum(axis=1))
    return dict(pairs=n, success=round(float(win.mean()),5),
                mc_se=round(float(win.std(ddof=1)/math.sqrt(repeats)),6))


def reflect(raw, v, alpha, uniforms):
    """Sample the sign-tilted distribution by reflecting selected negative inputs."""
    raw, v, uniforms = [np.asarray(x,float) for x in (raw,v,uniforms)]
    if not (0 <= alpha <= 1 and raw.shape[-1]==v.shape[-1]
            and raw.shape[:-1]==uniforms.shape and ((uniforms>=0)&(uniforms<1)).all()
            and np.isfinite(raw).all() and np.isfinite(v).all()):
        raise ValueError("invalid raw shape, tilt, direction, or uniform array")
    norm = np.linalg.norm(v,axis=-1,keepdims=True)
    if (norm==0).any():
        raise ValueError("zero direction")
    unit = v / norm
    a = (raw * unit).sum(-1)
    if a.shape != uniforms.shape:
        raise ValueError("direction does not match batch")
    return raw - 2*np.where((a<0)&(uniforms<alpha), a, 0)[...,None]*unit


def compute():
    p, beta, alpha, repeats = .30, .02, .50, 10000
    laws = [("shared_threshold", 2*beta),
            ("independent_futures", 2*p*(1-p)+2*beta**2),
            ("max_disagreement", 2*min(p,1-p))]
    ans = []
    for dim in (8, 64):
        for label, omega in laws:
            trials = [simulate(p,beta,omega,dim,n,repeats,82600+dim+100*n+len(ans))
                      for n in (64, 256, 1024, 4096)]
            ans.append(dict(label=label, dim=dim, omega=omega, trials=trials))
    return dict(kind="synthetic_only", p=p, beta=beta, alpha=alpha,
                oracle_gain=alpha*beta, kl_nats=round(kl_sign(alpha),8), repeats=repeats,
                experiment=ans, resolution=[resolution(k,.05) for k in (2,4,8,16)])


if __name__ == "__main__":
    print(json.dumps(compute(), indent=2))
