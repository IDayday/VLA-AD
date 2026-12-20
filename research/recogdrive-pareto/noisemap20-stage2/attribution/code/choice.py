"""Separately versioned choice rules. All inputs are from the current observation."""

import numpy as np
from progress import choose

METHODS = ("H1", "H2", "H3", "H4")
TARGETS = ("FH", "FP", "FHP")


def calculate(original, auxiliary, pi, cutoff=None):
    assert original.shape == auxiliary.shape == (*pi.shape, 3) and pi.shape[-1] == 8
    assert all(np.isfinite(a).all() for a in (original, auxiliary, pi))
    assert np.allclose(pi.sum(-1), 1, atol=1e-5)
    base = pi.argmax(-1)
    f = original[..., 1]
    old = np.clip((12 * original[..., 0] - 7 * f) / 5.0, 0.0, f)
    fh, fp, fhp = np.moveaxis(auxiliary, -1, 0)
    violated = np.stack([fh > f, fp > f, fhp > np.minimum(fh, fp), fhp > f], -1)
    fh = np.clip(fh, 0.0, f)
    fp = np.clip(fp, 0.0, f)
    fhp = np.clip(fhp, 0.0, np.minimum(fh, fp))
    pred = np.stack([fh, fp, fhp], -1)

    def get(v, z=base):
        return np.take_along_axis(v, z[..., None], -1)

    eligible = (f >= get(f)) & (fh >= get(fh))

    def pick(q, legal=eligible):
        v = np.where(legal, q, -np.inf)
        w = np.where(v == v.max(-1, keepdims=True), pi, -1.0).argmax(-1)
        assert get(legal, w).all()
        return w

    full = choose(original, pi)
    assert np.array_equal(full, pick(old, f >= get(f)))
    delta = (get(old, full) - get(old))[..., 0]
    assert delta.min() >= 0
    z = dict(D0=base, FullFP=full, H1=pick(old), H2=pick(fp), H3=pick(fhp))
    if cutoff is not None:
        z["H4"] = np.where(delta >= cutoff, full, base)
    return z, delta, violated, pred


def threshold(z, gap):
    sw = z["FullFP"] != z["D0"]
    qty = int((z["H3"] != z["D0"]).sum())
    levels, counts = np.unique(gap[sw].astype(float), return_counts=True)
    options = np.r_[levels, 2.0]
    actual = np.r_[np.cumsum(counts[::-1])[::-1], 0]
    i = np.lexsort((actual, np.abs(actual - qty)))[0]
    cut = float(options[i])
    return dict(
        cutoff=cut,
        full_switch=int(sw.sum()),
        target=qty,
        actual=int(actual[i]),
        ties=int(counts.max(initial=0)),
        rows=int(len(gap)),
    )
