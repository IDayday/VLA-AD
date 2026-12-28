"""R36 four preassigned pairs per scene. No torch, simulator, or reward dependency."""
import numpy as np
from r36_boundary_pairs import scalar_pair

ARMS = ("I", "H", "N", "P", "T05", "T10", "T20", "Q")
TARGETS = {"T05": .05, "T10": .1, "T20": .2}
SEED = 360071
BAND = .05
FLOOR = 1.e-6


def rng(row, stream):
    return np.random.default_rng([SEED, int(row), int(stream)])


def broad(row):
    return rng(row, 1).standard_normal((8, 6, 8, 3)).astype("f")


def independent(row):
    return rng(row, 2).standard_normal((4, 2, 6, 8, 3)).astype("f")


def project(g, d):
    return g - (g*d).sum(1, keepdims=True)*d


def orthogonal(row, d):
    return project(rng(row, 3).standard_normal((4, 24)), d)


def tapes(row, direction, proxy, live, event_mask=None):
    """direction from pilot + new prefix ONLY. proxy(w, e5) returns signed m,s.
    First 4 states of the input tapes are eps0 through eps3; e5 is fresh.
    Q may condition its coupling on e5 because each scalar remains Gaussian
    conditional on e5, w, prefix and pilot. No branch selection by leaf outcomes.
    """
    raw = independent(row)
    split = raw.copy()
    split[:, 1, :4] = split[:, 0, :4]
    d = np.asarray(direction, float).reshape(4,24)
    norm = np.linalg.norm(d, axis=1)
    live = np.asarray(live, bool).reshape(4) & (norm > FLOOR)
    if not np.isfinite(d).all():
        raise FloatingPointError("nonfinite direction")
    d = d / np.where(live, norm, 1.)[:,None]
    d[~live] = np.eye(24)[0]
    w = orthogonal(row, d)
    e5 = raw[:,0,5].copy()
    if live.any():
        m, s = (np.asarray(x, float).reshape(4) for x in proxy(w.reshape(4,8,3), e5))
    else:
        m = s = np.zeros(4)
    m, s = np.where(live, m, 0.), np.where(live, s, 0.)
    if not np.isfinite([m,s]).all():
        raise FloatingPointError("nonfinite physical proxy")
    scale = np.abs(s)
    # The guards for small sensitivities depend only on shared information.
    usable = live & (scale > FLOOR)
    a0, a1, a2 = rng(row, 4).standard_normal((3,4))
    coords = np.stack([a1, a2], axis=1)
    rnd = rng(row, 5).standard_normal((4,24))
    rnd /= np.linalg.norm(rnd, axis=1, keepdims=True)
    q1, q2, k = scalar_pair(rng(row, 6), m, np.where(usable, s, 0.), BAND)
    k = np.where(k >= 1e-10, k, 0.)
    if event_mask is not None:
        k = np.where(np.asarray(event_mask,bool).reshape(4),k,0.)
    out, meta = {}, {}
    for tag in ARMS:
        gamma = np.ones(4)
        b, axis, common = coords, d, w
        if tag == "N":
            axis, common = rnd, orthogonal(row, rnd)
        elif tag in TARGETS:
            gamma = np.minimum(1., TARGETS[tag] / (np.sqrt(2.)*np.maximum(scale,FLOOR)))
            gamma[~usable] = 1.
            b = np.sqrt(1.-gamma[:,None]**2)*a0[:,None] + gamma[:,None]*coords
        elif tag == "Q":
            b = np.where((k>0)[:,None], np.column_stack([q1, q2]), coords)
        if tag in ("I","H"):
            tape = raw if tag == "I" else split
        else:
            tape = split.copy()
            v = common[:,None,:] + b[:,:,None]*axis[:,None,:]
            tape[live,:,4] = v[live].reshape(-1,2,8,3)
            tape[live,:,5] = e5[live,None]
        out[tag] = tape
        physical = (tag not in ("I","H","N")) & live
        meta[tag] = dict(live=live, used=physical, usable=usable, gamma=gamma,
                         scalar=b, axis=axis, m=m, s=s, k=k,
                         pred=m[:,None]+s[:,None]*b)
    return out, meta
