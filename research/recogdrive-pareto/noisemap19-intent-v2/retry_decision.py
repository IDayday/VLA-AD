"""Paired one-slot decision on a held-out replay bank after a common failed prefix.

At most 9 logical slots on either path. No ranking by hidden outcomes.
Not used to train or steer the fixed-budget schedules.
"""
import numpy as np


def counterfactual(banks, pi, group, weights):
    rank = np.argsort(-pi, axis=1, kind="stable")
    rows = np.arange(len(pi))
    k, alt = rank[:, 0], rank[:, 1]
    out = {}
    for n in (1, 2, 4, 8):
        results = []
        for bank in banks:
            def gather(req, indices):
                mask = bank["F"][rows, req, indices]
                score = bank["PDMS"][rows, req, indices]
                label = bank["label"][rows, req, indices]
                target = req if mask.ndim == 1 else req[:, None]
                return (mask & (score >= .90-1.e-7) & (label == target),
                        np.where(mask, score, 0.), mask.astype(float), bank["NC"][rows, req, indices])
            hit, prev, _, _ = gather(k, slice(0, n))
            risk = ~hit.any(1)
            before = prev.max(1)
            result = {"risk": risk.astype(float)}
            for tag, req, j in (("retry", k, n), ("switch", alt, 0)):
                got, score, valid, nc = gather(req, j)
                for name, v in (("hit", got), ("F", valid), ("NC", nc),
                                ("delta_best", np.maximum(0., score-before)),
                                ("improve_02", (score >= np.maximum(.90, before+.02)-1.e-7))):
                    result[tag+"_"+name] = risk * v
            results.append(result)
        # Ratios of equal-source-log masses. Keep the same support for both alternatives.
        def collapse(key):
            a = np.mean([r[key] for r in results], axis=0)
            return np.bincount(group, weights=a) / np.bincount(group)
        risk = collapse("risk")
        den = weights @ risk
        good = den > 0
        cells = dict(prefix=n, risk_by_key=[int(r["risk"].sum()) for r in results],
                     risk_logs=int((risk > 0).sum()), risk_mass=float(risk.mean()),
                     valid_resamples=int(good.sum()))
        if risk.sum():
            for name in ("hit", "F", "NC", "delta_best", "improve_02"):
                a, b = [collapse(tag+"_"+name) for tag in ("retry", "switch")]
                sample = (weights[good] @ (b-a)) / den[good]
                cells[name] = dict(retry=float(a.sum()/risk.sum()),
                                   switch=float(b.sum()/risk.sum()),
                                   diff=float((b-a).sum()/risk.sum()),
                                   interval=(np.quantile(sample, [.025, .975]).tolist()
                                             if len(sample) and cells["risk_logs"] >= 2 else None))
        out[str(n)] = cells
    return out


def self_test():
    n = 4
    pi = np.broadcast_to([.7, .3, 0., 0., 0., 0., 0., 0.], (n, 8))
    shape = (n, 8, 16)
    a = dict(F=np.ones(shape, bool), PDMS=np.full(shape, .4),
             label=np.broadcast_to(np.arange(8)[None,:,None], shape), NC=np.ones(shape))
    a["PDMS"][:, 1] = .95
    a["PDMS"][0, 0, 0] = .98
    a["PDMS"][2, 0, 1] = .92
    z = counterfactual([a, a], pi, np.array([0, 0, 1, 1]), np.eye(2))
    assert z["1"]["risk_by_key"] == [3, 3] and z["2"]["risk_by_key"] == [2, 2]
    np.testing.assert_allclose(z["1"]["hit"]["diff"], 2/3)
    assert z["8"]["improve_02"]["switch"] == 1.
    a["PDMS"][:] = 1.
    assert counterfactual([a, a], pi, np.array([0,0,1,1]), np.eye(2))["1"]["risk_mass"] == 0
    print("Paired retry/switch, common-prefix conditioning and empty-risk checks passed")


if __name__ == "__main__":
    self_test()
