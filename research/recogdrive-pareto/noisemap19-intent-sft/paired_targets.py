"""Research loss helpers. Not a trainer. One fixed scene and noise level per call.

All bank-dependent computations in this file are training targets only.
No bank or posterior conditioning is allowed in the actual planner.
"""
import argparse
import numpy as np
from condition_gap import class_balanced_weights, _posterior, _metrics


def posterior_targets(plans, labels, u, alpha_bar, anchor, rng, weights=None):
    """Prepare one independent partner per true anchor, without a rejection loop.

    plans [K,8,3] are normalized. anchor [B] is the ground-truth intent that
    produced each u [B,8,3] via a clean plan sampled from the given joint prior.
    alpha_bar is a scalar. rng is a separate numpy.random.Generator.
    Returns second request [B], target epsilon differences [B,8,3].
    Use the EXACT SAME u, t and scene for the two network evaluations.
    """
    plans, labels = np.asarray(plans, float), np.asarray(labels)
    u, anchor = np.asarray(u, float), np.asarray(anchor)
    w = class_balanced_weights(labels)
    if weights is not None:
        w = np.asarray(weights, float)
    if (w.shape != labels.shape or not np.isfinite(w).all() or np.any(w < 0)
            or not np.isfinite(w.sum()) or w.sum() <= 0):
        raise ValueError("Bad prior weights")
    if (plans.shape != (len(labels), 8, 3) or u.ndim != 3 or u.shape[1:] != (8,3)
            or not len(u) or not np.isfinite(plans).all() or not np.isfinite(u).all()
            or anchor.shape != (len(u),) or anchor.dtype.kind not in 'iu'
            or not np.isscalar(alpha_bar) or not 0 <= alpha_bar < 1):
        raise ValueError("Invalid scene, noisy actions, anchor or signal power")
    keep = w > 0
    y = labels[keep]
    classes = np.unique(y)
    if not np.isin(anchor, classes).all():
        raise ValueError("Anchor absent from positive-mass bank")
    p, means = _posterior(u.reshape(-1, 24), np.sqrt(alpha_bar)*plans[keep].reshape(-1,24),
                          np.sqrt(1-alpha_bar), np.log(w[keep]/w.sum()),
                          [np.flatnonzero(y == c) for c in classes])
    cdf = p.cumsum(1)
    cdf[:, -1] = 1.
    partner = (rng.random(len(u))[:, None] >= cdf).sum(1)
    row = np.arange(len(u))
    z = np.searchsorted(classes, anchor)
    delta = means[row, z] - means[row, partner]
    return classes[partner], delta.reshape(u.shape)


def difference_loss(pred_anchor, pred_partner, target_difference):
    """Scalar mean over B*24. Use float32 tensors for PyTorch training.

    The caller converts target_difference to the device and detaches it.
    Use deterministic forward evaluation or coupled internal dropout masks.
    """
    if not (pred_anchor.shape == pred_partner.shape == target_difference.shape):
        raise ValueError("No broadcasting allowed")
    return .5 * ((pred_anchor - pred_partner - target_difference)**2).mean()


def margin_loss(pred_anchor, pred_other, eps, margin):
    """Alternative intervention for unambiguous different classes only.

    Same u and eps. pred_other refers to the SAME target with a mismatched
    class. Supply eligible rows only. Not intended to run with difference_loss.
    """
    if not (pred_anchor.shape == pred_other.shape == eps.shape) or not margin > 0:
        raise ValueError("Check shapes and margin")
    a = ((pred_anchor - eps)**2).reshape(len(eps), -1).mean(1)
    b = ((pred_other - eps)**2).reshape(len(eps), -1).mean(1)
    return (margin + a - b).clip(min=0).mean()


def self_test():
    r = np.random.default_rng(931)
    x = r.normal(size=(5,8,3)) * .18
    y = np.array([1,1,3,4,4])
    c = np.unique(y)
    w = class_balanced_weights(y)
    u = r.normal(size=(1,8,3))
    p, m = _posterior(u.reshape(1,24), x.reshape(-1,24)*.6, .8, np.log(w),
                      [np.flatnonzero(y == j) for j in c])
    f = r.normal(size=m.shape)
    diag = _metrics(p,m,f)
    # Sum over every possible pair, including the diagonal.
    exact = sum(p[0,i]*p[0,j]*difference_loss(f[0,i], f[0,j], m[0,i]-m[0,j])
                for i in range(len(c)) for j in range(len(c)))
    np.testing.assert_allclose(exact, diag["G"][0]-diag["J"][0], rtol=1.e-12)
    a = r.choice(c, 16000, p=p[0])
    b, delta = posterior_targets(x, y, np.repeat(u,len(a),axis=0), .36, a, r)
    i, j = np.searchsorted(c, a), np.searchsorted(c, b)
    assert np.any(i==j) and np.any(i!=j)
    np.testing.assert_allclose(delta.reshape(-1,24), m[0,i]-m[0,j], atol=1e-12)
    np.testing.assert_allclose([(b==k).mean() for k in c], p[0], atol=.015)
    assert abs(difference_loss(f[0,i], f[0,j], delta.reshape(-1,24))-exact) < .03
    assert difference_loss(m[0,i],m[0,j],delta.reshape(-1,24)) < 1e-20
    np.testing.assert_allclose(margin_loss(u, u, u, .1), .1)
    assert margin_loss(u, u+1, u, .1) == 0
    single, d = posterior_targets(x, y, u, .5, np.array([1]), r, weights=[1,0,0,0,0])
    assert single[0]==1 and not d.any()
    print("PASS: posterior partner draws, target orientation, loss identity and margin saturation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true", required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Do not use -O")
    self_test()
