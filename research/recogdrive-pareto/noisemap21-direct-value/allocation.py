"""Fixed iid challenger distribution with minimum visitation probabilities.
No dependence on unseen feedback. A values used in training must be past-only estimates.
"""
from pathlib import Path
import json
import math
import numpy as np


def allocate(second, rho, pairs, floor=.001):
    """For z != r, minimize sum(second/q) subject to support and per-class discovery."""
    a = np.asarray(second,dtype=float)
    rho = np.asarray(rho,dtype=float)
    if (a.ndim!=1 or len(a)==0 or a.shape!=rho.shape or not isinstance(pairs,int)
        or pairs<1 or floor<=0 or not np.isfinite(floor) or not np.isfinite(a).all()
        or not np.isfinite(rho).all() or (a<0).any() or (rho<0).any() or (rho>1).any()):
        raise ValueError("invalid allocation inputs")
    lower = np.maximum(floor,1-(1-rho)**(1/pairs))
    if lower.sum()>1+1e-12:
        raise ValueError("infeasible lower bounds for this feedback budget")
    if lower.sum()>=1-1e-12:
        return lower/lower.sum()
    q = lower.copy()
    active = np.ones(len(a),bool)
    while active.any():
        rest = 1-q[~active].sum()
        w = np.sqrt(a[active])
        if w.sum()==0:
            q[active] += (rest-q[active].sum())/active.sum()
            break
        proposal = rest*w/w.sum()
        hit = proposal<lower[active]
        if not hit.any():
            q[active] = proposal
            break
        active[np.flatnonzero(active)[hit]] = False
    np.testing.assert_allclose(q.sum(),1.,atol=1e-12,rtol=0)
    if (q<lower-1e-12).any():
        raise ArithmeticError("lower bound")
    return q


def panel(model):
    file = Path(__file__).resolve().parent.parent/'noisemap20-value-results/data'/f'{model}-discovery.json'
    data = json.loads(file.read_bytes())
    idx = np.triu_indices(8,1)
    c = np.asarray(data['covariance'])
    var = c.diagonal()
    paired,indep = [np.asarray(data[key])[idx] for key in ('paired_variance4','independent_variance4')]
    np.testing.assert_allclose(paired,((var[:,None]+var[None,:]-2*c)/4)[idx])
    np.testing.assert_allclose(indep,((var[:,None]+var[None,:])/4)[idx])
    p = data["panels"]["D0"]["16"]
    diff = p["deltas"]["independent"]
    assert math.isclose(p['guided']['R'][0]-p['independent']['R'][0],diff['R'][0],abs_tol=1e-7)
    return dict(positive_cov_pairs=int((c[idx]>0).sum()),paired=float(paired.mean()),
                independent=float(indep.mean()),relative_variance_reduction=1-paired.sum()/indep.sum(),
                guided_minus_independent_R=diff["R"],flip_delta_pp=diff["flip"])


if __name__=="__main__":
    print(json.dumps({m:panel(m) for m in ('D0','neg','High')},indent=2))
