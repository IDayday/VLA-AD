"""Evaluate fixed-budget sampling, controlled response, and a separate one-shot policy."""
import numpy as np
from maneuvers import classify, allocate, encoding


def requests(prob, compare_budget):
    top = int(np.argmax(prob))
    ids = [top] + list(range(8)) + list(np.repeat(np.arange(8), 2))
    slots = [0] + [1]*8 + list(range(2, 18))
    if compare_budget:
        ids += list(allocate(prob)) + [top]*16
        slots += list(range(2, 18)) * 2
    return np.asarray(ids), np.asarray(slots)


def evaluate(data, prob, arm, prior, generate, replay, compare_budget=False, key=43):
    per, trace = [], []
    # One new sample for deployment. Eight common-tape requests are diagnostic.
    # Each actual 16-slot arm has independent within-arm noise, including C2.
    for i, (r, pi) in enumerate(zip(data, prob, strict=True)):
        ids, slots = requests(pi, compare_budget)
        keys = key * 1000000 + 32 * i + slots
        plans = generate(r["row"], encoding(ids, arm, prior), keys)
        v = replay([r["row"]] * len(plans), plans)
        realized = classify(v["track"])
        plan = classify(plans)
        f, pdms, nc = v["F"], v["PDMS"], v["NC"]
        s = r["support"]
        n = int(s.sum())
        event = f & (ids == realized)
        hit = event[1:9] & s
        pairs = n * (n - 1)
        # Count a request once, including failed and unrealized controls.
        row = dict(single_PDMS=pdms[0], single_NC=nc[0], single_F=f[0],
                   single_intent=event[0], route_witness=s[ids[0]],
                   pair=float(hit.sum() * (hit.sum()-1) / pairs) if pairs else np.nan,
                   hit=float(hit.sum()/n) if n else np.nan,
                   plan_hit=float(((ids == plan)[1:9] & s).sum()/n) if n else np.nan,
                   matched_all=event[1:9].mean(), multi=n >= 2,
                   controlled_F=f[1:9].mean(), single_known=n > 0)
        for j, tag in enumerate(("uniform", "top3", "singleclass") if compare_budget else ("uniform",)):
            sl = slice(9 + 16*j, 25 + 16*j)
            mask = f[sl]
            seen = np.unique(realized[sl][mask])
            valid = mask.any()
            row.update({tag + "_classes": len(seen), tag + "_any": valid,
                        tag + "_coverage": s[seen].sum()/n if n else np.nan,
                        tag + "_best_zero_if_empty": pdms[sl][mask].max() if valid else 0.,
                        tag + "_F": mask.mean(), tag + "_NC": nc[sl].mean(),
                        tag + "_mean": pdms[sl].mean(),
                        tag + "_matched": event[sl].mean()})
        trace.append(np.column_stack((ids, realized, plan, f, pdms, nc)))
        per.append(row)
    return {k: np.asarray([v[k] for v in per], float) for k in per[0]}, np.stack(trace)


def summarize(data, vals, trace):
    logs = np.asarray([r["log"] for r in data])
    natural = np.asarray([r["natural"] for r in data])
    support = np.stack([r["support"] for r in data])
    out = {}
    for name, mask in (("natural", natural), ("turn_only", ~natural), ("all", np.ones(len(data), bool))):
        if not mask.any():
            continue
        group = dict(n=int(mask.sum()), logs=len(set(logs[mask])))
        for k, v in vals.items():
            ok = mask & np.isfinite(v)
            avg = [v[ok & (logs == log)].mean() for log in np.unique(logs[ok])]
            group[k] = dict(frames=int(ok.sum()), logs=len(avg),
                            mean=float(np.mean(avg)) if avg else None)
        f = trace[mask, 1:9, 3].astype(bool)
        got = np.where(f, trace[mask, 1:9, 1].astype(int), 8)
        # Column 8 = failure. Missing witness is unknown, not a negative label.
        group["controlled_matrix"] = [np.bincount(got[:, k], minlength=9).tolist()
                                      for k in range(8)]
        group["witness_matrix"] = [np.bincount(got[support[mask, k], k], minlength=9).tolist()
                                   for k in range(8)]
        out[name] = group
    return out
