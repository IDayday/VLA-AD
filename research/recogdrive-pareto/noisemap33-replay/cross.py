"""R33 E/F router swaps. All arrays are aligned on the generator's scene rows.

This module only manipulates cached scores. The caller owns inference, any
missing LIVE calls, joining by scene, and the per-log reductions.
"""
import numpy as np

LIVE = tuple(range(320101, 320107))
COLUMNS = ("S", "NC", "DAC", "progress", "TTC", "comfort", "direction", "F")


def requests(router, blocked):
    """Greedy requests from pre-generation probabilities, with R32 tie rules."""
    p = np.asarray(router["pi"])
    mask = np.arange(p.shape[1]) == np.asarray(blocked)[:, None]
    return {"live": p.argmax(1), "alt_live": np.where(mask, -np.inf, p).argmax(1)}


def cached(generator, req, keys):
    """Reuse only LIVE samples of the same generator, request AND noise keys.

    One origin per scene: 0 needs inference for these keys, 1 native, 2 alternate.
    Native takes precedence when the two stored requests coincide.
    """
    req, keys = np.asarray(req), tuple(keys)
    values = np.full((len(req), len(keys), 9), np.nan, dtype=np.float64)
    origin = np.zeros(len(req), dtype=np.uint8)
    if not all(k in LIVE for k in keys):
        return values, origin
    columns = [LIVE.index(k) for k in keys]
    for code, z, source in ((1, "z", "live"), (2, "alt_z", "alt_live")):
        if z in generator and source in generator:
            use = (origin == 0) & (generator[z] == req)
            values[use] = generator[source][use][:, columns]
            origin[use] = code
    return values, origin


def live_events(y, req, blocked):
    """Per-key events on supplied LIVE outcomes. Unfilled slots have observed=0."""
    y = np.asarray(y)
    observed = np.isfinite(y[..., 0])
    actual = y[..., 8]
    match = observed & (actual == np.asarray(req)[:, None])
    allowed = observed & (actual != np.asarray(blocked)[:, None])
    passed = observed & (y[..., 7] == 1)
    wins = match & passed
    out = {name: np.where(observed, y[..., j], 0.) for j, name in enumerate(COLUMNS)}
    score = out["S"]
    out.update(observed=observed, match=match, W=wins, W90=wins & (score >= .90),
               S90=observed & (score >= .90), WS=wins*score, FS=passed*score,
               low60=observed & (score < .60), zero=observed & (score == 0.),
               actually_allowed=allowed, feasible_allowed=allowed & passed,
               passed_wrong=passed & ~match, blocked_execution=observed & ~allowed)
    return out


def _repeat(h, pi, req, label, out):
    """Two successes per command. Recursion also handles continuous WS as R32."""
    rows = np.arange(len(req))
    none = np.ones(len(req))
    one = np.zeros(len(req))
    for x in h.T:
        one = one*(1.-x) + none*x
        none = none*(1.-x)
    # Exclude the candidate itself from its possible backups. Avoid division
    # by 1 - h_i, which vanishes for binary repeat successes.
    miss = 1.-h
    left = np.ones_like(miss)
    right = np.ones_like(miss)
    left[:, 1:] = np.cumprod(miss[:, :-1], axis=1)
    right[:, :-1] = np.cumprod(miss[:, :0:-1], axis=1)[:, ::-1]
    paired = h*(1.-left*right)
    out["any2_"+label] = 1.-none-one
    out["repeat_g_"+label] = h[rows, req]
    out["repeat_pi_"+label] = (pi*h).sum(1)
    out["C_g_"+label] = paired[rows, req]
    out["C_pi_"+label] = (pi*paired).sum(1)
    if not label.startswith("WS"):
        n = h.sum(1)
        out["n_repeat_"+label] = n
        out["exactly2_"+label] = n == 2
        out["missed_"+label] = (n >= 2) & (h[rows, req] == 0)


def joint(audit, pi, req, blocked=None):
    """Scene vectors from the generator's fixed 8 x 2 forced pool.

    For alt_live pass blocked so that the masked request cannot provide backup.
    _no_stop deletes successes of class zero without changing selected requests.
    The two forced-key scores are raw sums and must stay separate from LIVE.
    """
    req = np.asarray(req, dtype=int)
    weights = np.array(pi, dtype=np.float64, copy=True)
    ids = np.arange(weights.shape[1])[None, :]
    allowed = np.ones_like(weights, dtype=bool)
    if blocked is not None:
        allowed = ids != np.asarray(blocked)[:, None]
        weights[~allowed] = 0.
        total = weights.sum(1, keepdims=True)
        np.divide(weights, total, out=weights, where=total > 0)
    rows = np.arange(len(req))
    score = audit[..., 0]
    win = (audit[..., 7] == 1) & (audit[..., 8] == ids[..., None])
    total_score = score.sum(2)
    out = {"pi_available": weights.sum(1) > 0,
           "S_g_sum": total_score[rows, req],
           "S_pi_sum": (weights*total_score).sum(1)}
    for key, success in (("W", win), ("W90", win & (score >= .90)), ("WS", win*score)):
        h = success.prod(2, dtype=np.float64)*allowed
        _repeat(h, weights, req, key, out)
        _repeat(h*(ids != 0), weights, req, key+"_no_stop", out)
    return out
