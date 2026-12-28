"""R36 paired-noise checks. Run with Python 3, NumPy and SciPy. No model or NAVSIM data.
All choices use information fixed before drawing the scalar. Only noise is returned.
The experiment never selects pairs by their realized rewards.
"""
import math
import numpy as np
from scipy.special import ndtr, ndtri

def scalar_pair(rng, center, slope, radius):
    """Conditional on the fixed context, each returned scalar is N(0,1).
    The estimated signed margin (meters) is center + slope * a.
    The two boundary bands have equal probability k. Outside them, re-sample
    from the complement. A zero slope recovers independent scalar draws.
    """
    m, s, h = np.broadcast_arrays(*[np.asarray(v, dtype=float)
                                    for v in (center, slope, radius)])
    if np.any(h < 0) or not all(np.isfinite(v).all() for v in (m, s, h)):
        raise ValueError("invalid margin, sensitivity or tolerance")
    ok = np.abs(s) > 1e-10
    denom = np.where(ok, np.abs(s), 1.)
    p = ndtr(-m / denom)
    k = np.where(ok, np.maximum(0., np.minimum(
        p - ndtr((-h - m) / denom), ndtr((h - m) / denom) - p)), 0.)
    u = rng.random(m.shape)
    t = rng.random(m.shape) * (1. - 2.*k)
    complement = np.where(t < p-k, t, t + 2.*k)
    v = np.where((u >= p-k) & (u < p), u+k,
                 np.where((u >= p) & (u < p+k), u-k, complement))
    def inv(x):
        x = np.clip(x, np.nextafter(0., 1.), np.nextafter(1., 0.))
        return np.where(s < 0, -1., 1.) * ndtri(x)
    return inv(u), inv(v), k

def paired_innovation(rng, direction, margin_proxy, radius):
    """direction has shape (batch,dim), for a single Gaussian transition.
    Before this call, determine direction from the prefix or an independent pilot.
    margin_proxy(w) uses shared orthogonal noise w, never an already drawn scalar.
    It returns nominal clearance in meters and the signed local derivative.
    Any shared subsequent innovations must be independent of w and the direction.
    """
    d = np.asarray(direction, dtype=float)
    if d.ndim != 2 or not np.isfinite(d).all():
        raise ValueError("direction shape")
    n = np.linalg.norm(d, axis=1, keepdims=True)
    if np.any(n < 1e-10):
        raise ValueError("choose fallback before drawing noise")
    d = d / n
    g = rng.standard_normal(d.shape)
    w = g - (g*d).sum(axis=1, keepdims=True)*d
    m, s = margin_proxy(w)
    a, b, k = scalar_pair(rng, np.broadcast_to(m, (len(d),)),
                          np.broadcast_to(s, (len(d),)), radius)
    if a.shape != (len(d),):
        raise ValueError("one scalar per row is required")
    return w + a[:, None]*d, w + b[:, None]*d, k

def summaries(x, y, m=.10, s=.20, h=.05):
    c1, c2 = m + s*x, m + s*y
    r1, r2 = (c1 > 0).astype(float), (c2 > 0).astype(float)
    near = (np.abs(c1) <= h) & (np.abs(c2) <= h)
    # theta shifts the mean margin m, derivative is phi(m/s)/s.
    full = .5*((r1-.5)*x + (r2-.5)*y)/s
    naive = .5*(r1-r2)*(x-y)/s
    return dict(local=((r1 != r2) & near).mean(), all_flip=(r1 != r2).mean(),
                grad=full.mean(), naive=naive.mean(), sd=full.std())

def run():
    r = np.random.default_rng(20261228)
    n = 2_000_000
    p = ndtr(-.5)
    left, right = p-ndtr(-.75), ndtr(-.25)-p
    print("Gaussian example, n =", n)
    print("exact P(local) iid, paired, true derivative",
          2*left*right, 2*min(left, right), math.exp(-.125)/(.2*math.sqrt(2*math.pi)))
    a, b, _ = scalar_pair(r, np.full(n, .1), .2, .05)
    for name, x, y in [("iid", a, r.normal(size=n)), ("opposite", a, -a),
                       ("boundary", a, b)]:
        row = summaries(x, y)
        print(name, {key:round(float(v), 6) for key, v in row.items()})
        assert abs(row["grad"]-1.76032663) < .008
        if name == "boundary":
            assert abs(row["local"]-2*min(left, right)) < .002
    del a,b,x,y
    # Optional one-coordinate control variate, predicted threshold 2.5 cm too high.
    # The target event is still defined only by the true margin.
    pred_m, s = .125, .2
    sa, sb, _ = scalar_pair(r, np.full(n, pred_m), s, .05)
    def residual(q):
        truth = (.10+s*q > 0).astype(float)
        proxy = (pred_m+s*q > 0).astype(float)
        naive = (truth-.5)*q/s
        correction = math.exp(-.5*(pred_m/s)**2)/(s*math.sqrt(2*math.pi))
        return naive, (truth-proxy)*q/s+correction
    for name, x, y in [("iid", sa, r.normal(size=n)), ("swap", sa, sb)]:
        for kind, pair in zip(["ordinary", "proxy-cv"], zip(residual(x), residual(y))):
            est = (pair[0]+pair[1])*.5
            print(name,kind,"mean, sd",round(float(est.mean()),6),round(float(est.std()),6))
            assert abs(est.mean()-1.76032663) < .008
    del sa,sb,x,y,pair,est
    # Independent scalar innovations after a shared component.
    r = np.random.default_rng(20261228)
    g, a, b = r.standard_normal((3, n))
    print("Unit variance threshold at zero. Expected derivative =", 1/math.sqrt(2*math.pi))
    for alpha in [.25, .50, 1.]:
        w = math.sqrt(1-alpha**2)*g
        x, y = w+alpha*a, w+alpha*b
        r1, r2 = (x>0).astype(float), (y>0).astype(float)
        full = .5*((r1-.5)*x + (r2-.5)*y)
        local = .5*(r1-r2)*(x-y)
        fixed = (.5*(r1+r2)-.5)*w+local
        print(alpha, "full, naive, restored", *(round(float(q.mean()), 6)
               for q in (full, local, fixed)))
        assert abs(fixed.mean()-1/math.sqrt(2*math.pi)) < .003
    # Check varying directions of response, dependent on orthogonal noise.
    d = np.array([1., 2., 3., -1.])
    d = d/np.linalg.norm(d)
    q, v, k = paired_innovation(r, np.tile(d,(200000,1)),
                        lambda w:(.1+.07*w[:,2], .2*np.sign(w[:,0])), .05)
    for a in [q, v]:
        assert np.max(np.abs(a.mean(0))) < .012
        assert np.max(np.abs(np.cov(a.T)-np.eye(4))) < .02
    assert np.max(np.abs((q-v) @ (np.eye(4)-np.outer(d,d)))) < 1e-12
    print("4D marginal moment and projected-difference checks passed")

if __name__ == "__main__":
    run()
