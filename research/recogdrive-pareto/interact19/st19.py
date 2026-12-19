"""One 4 s space-time corridor per relative ordering, solved with a small convex QP."""

import numpy as np
from functools import lru_cache
import casadi as ca


@lru_cache(None)
def solver():
    return ca.conic(
        "st",
        "daqp",
        {"h": ca.Sparsity.dense(16, 16), "a": ca.Sparsity.dense(128, 16)},
        {"error_on_fail": False, "daqp": {"iter_limit": 400}},
    )


T = np.arange(1, 17) * 0.25
V = np.tril(np.ones((16, 16))) * 0.25
S = (V - 0.125 * np.eye(16)) @ V
D = np.diff(np.eye(16), axis=0)
D0 = np.eye(16)[0]


def clock(v0, a0, end, ve, cap, lo, hi, head=None, tail=None, jerk=7.8, delay=0):
    # Decision variables are forward accelerations. S, V integrate piecewise constant control.
    if np.any(lo > hi) or end <= 0 or end > v0 * 4 + 34:
        return
    A = np.vstack([V, S, D, D0])
    b = np.r_[cap - v0, hi - v0 * T, np.full(15, jerk * 0.25), a0 + 2.35]
    lower = np.r_[np.full(16, 0.10 - v0), lo - v0 * T, np.full(15, -jerk * 0.25), a0 - 2.35]
    if head is not None:
        # Room to brake while closing on a slower leader. Not a replacement for replay TTC.
        bound, speed = head
        mask = np.isfinite(bound)
        A = np.vstack([A, (S + 0.95 * V)[mask]])
        b = np.r_[b, (bound - v0 * T + 0.95 * (speed - v0))[mask]]
        lower = np.r_[lower, np.full(mask.sum(), -1e4)]
    if tail is not None:
        bound, speed = tail
        mask = np.isfinite(bound)
        A = np.vstack([A, (S + 0.65 * V)[mask]])
        lower = np.r_[lower, (bound - v0 * T + 0.65 * (speed - v0))[mask]]
        b = np.r_[b, np.full(mask.sum(), 1e4)]
    if np.any(lower > b):
        return
    H = 0.07 * np.eye(16) + 0.33 * D.T @ D + 0.18 * np.outer(D0, D0)
    G = -0.18 * a0 * D0
    for a, ref, w in [
        (S[-1], end - v0 * 4, 1.5),
        (V[-1], ve - v0, 0.68),
        (S[7], end * 0.5 - 2 * v0 + delay, 0.09),
    ]:
        H += w * np.outer(a, a)
        G -= w * ref * a
    m = len(b)
    mat = np.zeros((128, 16))
    mat[:m] = A
    opt = solver()
    q = opt(
        h=H,
        g=G,
        a=mat,
        lba=np.r_[lower, np.full(128 - m, -1.0e4)],
        uba=np.r_[b, np.full(128 - m, 1.0e4)],
        lbx=-5.6,
        ubx=3.85,
    )
    if not opt.stats()["success"]:
        return
    acc = np.array(q["x"]).ravel()
    if not np.isfinite(acc).all() or np.max(A @ acc - b) > 1e-5 or np.max(lower - A @ acc) > 1e-5:
        return
    return (S @ acc + T * v0)[1::2]


def project(u):
    ti = np.arange(41) * 0.1
    return np.interp(T, ti, u.s), np.interp(T, ti, np.gradient(u.s, 0.1)).clip(0, 28)
