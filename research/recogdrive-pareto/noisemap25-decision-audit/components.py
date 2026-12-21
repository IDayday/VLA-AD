"""Frozen Dense4096, K=16. Oracle substitutions measure decision sensitivity only.

No labels enter the scorer. After locking all scores we replace any subset of
the five inputs to the PDMS formula in *all* slots, reselect, then measure true
selected S. The Shapley game is that selected S, not a prediction-error metric.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

from routing import Z

FACTORS = ("NC", "DAC", "EP", "TTC", "Comfort")  # DDC affects F, not this S
FULL = (1 << len(FACTORS)) - 1


def formula(p):
    nc, dac, ep, ttc, comfort = np.moveaxis(p, -1, 0)
    return nc*dac*(5*ep + 5*ttc + 2*comfort)/12


def subset_name(mask):
    return "+".join(k for j, k in enumerate(FACTORS) if mask & (1 << j)) or "raw"


def analyze(q, pred, y):
    """Return per-scene-key metrics, subset outcomes and signed contributions."""
    q, pred, y = map(np.asarray, (q, pred, y))
    if (q.ndim != 2 or q.shape[1] != 16 or not len(q) or pred.shape != q.shape+(5,)
            or y.shape != q.shape+(9,) or not all(np.isfinite(a).all() for a in (q, pred, y))
            or pred.min() < 0 or pred.max() > 1 or y[..., :7].min() < 0
            or y[..., :7].max() > 1.00001 or not np.isin(y[..., 8], np.arange(8)).all()):
        raise ValueError("expected finite Q[N,16], predicted factors[N,16,5], outcomes[N,16,9]")
    np.testing.assert_allclose(formula(pred), q, rtol=0, atol=2e-7)
    truth = y[..., 1:6]
    s, f = y[..., 0].astype(float), y[..., 7]
    np.testing.assert_allclose(formula(truth), s, rtol=0, atol=1e-6)
    np.testing.assert_array_equal(f, (y[..., [1, 2, 4, 5, 6]] >= .999999).all(-1))
    w = (f == 1) & (y[..., 8] == Z)
    high = y[..., 0] >= .90
    i = np.arange(len(q))
    raw = q.argmax(1)
    delivered, best = s[i, raw], s.max(1)
    gap = best-delivered
    large = gap >= .30
    missed = high.any(1) & ~high[i, raw]
    rescue = missed & (delivered < .60)
    out = dict(S=delivered, F=f[i, raw], W=w[i, raw], W90=(w & high)[i, raw],
               WS=w[i, raw]*delivered, oracle_S=best, regret=gap, miss90=missed,
               missed90_loss=gap*missed, avoidable_low=rescue, rescue_below60=gap*rescue,
               large_rate=large, large_loss=gap*large)
    sorted_q = np.sort(q.astype(float), axis=1)
    margin = sorted_q[:, -1] - sorted_q[:, -2]
    buckets = {"lt1": margin < .01, "1to5": (margin >= .01) & (margin < .05),
               "ge5": margin >= .05}
    for name, cell in buckets.items():
        prefix = "margin_"+name+"_"
        out.update({prefix+"rate": cell, prefix+"loss": gap*cell,
                    prefix+"large_rate": cell & large, prefix+"large_loss": gap*cell*large,
                    prefix+"rescue_loss": gap*cell*rescue})
    np.testing.assert_allclose(sum(out[f"margin_{k}_large_loss"] for k in buckets), gap*large)
    # Count a buried opportunity once, even when several alternatives qualify.
    q_high = np.where(high, q, -np.inf).max(1)
    for cut in (60, 80, 90):
        for name, cell in (("all_high_Qlt", q_high < cut/100), ("winner_Qlt", q[i, raw] < cut/100)):
            for group, eligible in (("miss90", missed), ("rescue", rescue)):
                key = f"{group}_{name}{cut}"
                out[key+"_rate"] = eligible & cell
                out[key+"_loss"] = gap*eligible*cell

    subsets = {}
    values = []
    for mask in range(FULL+1):
        # Keep the exact archived endpoints for near ties and use first-slot argmax throughout.
        if mask == 0:
            score = q
        elif mask == FULL:
            score = s
        else:
            take = (mask & (1 << np.arange(len(FACTORS)))) != 0
            score = formula(np.where(take, truth, pred))
        j = score.argmax(1)
        chosen = s[i, j]
        delta = chosen-delivered
        values.append(chosen)
        subsets[subset_name(mask)] = dict(
            S=chosen, F=f[i, j], W=w[i, j], W90=(w & high)[i, j],
            delta_S=delta, delta_F=f[i, j].astype(float)-f[i, raw],
            delta_W90=(w & high)[i, j].astype(float)-out["W90"],
            switched=j != raw, gain=np.maximum(delta, 0), harm=np.maximum(-delta, 0),
            delta_large=delta*large, delta_rescue=delta*rescue)
    shapley = {}
    for j, name in enumerate(FACTORS):
        bit = 1 << j
        shapley[name] = sum((values[m | bit]-values[m]) /
                            (len(FACTORS)*math.comb(len(FACTORS)-1, bin(m).count("1")))
                            for m in range(FULL+1) if not (m & bit))
    np.testing.assert_allclose(sum(shapley.values()), gap, atol=1e-12, rtol=0)
    return out, subsets, shapley


def infer(old, rows, plans, batch, device):
    """Same inference and request order as routing.infer, retaining the five factors."""
    import torch
    from eval23 import Decision, Frames, check
    from heads import combine
    one, pool = (Decision(old/"Dense4096", k, device) for k in (1, 16))
    check(pool.rule == "formula", "expected formula readout")
    frames = Frames(os.environ["FEATURE_LOCAL"], os.environ["NAV8"])
    qs, vs, ps = [], [], []
    with torch.no_grad():
        for start in range(0, len(rows), batch):
            tokens, state = [torch.stack(a) for a in zip(*(frames(r) for r in rows[start:start+batch]))]
            vs.append(one.bind(tokens, state).v.cpu().numpy().repeat(2, axis=0))
            pool.bind(tokens.repeat_interleave(2, 0), state.repeat_interleave(2, 0))
            raw = plans[start:start+batch].reshape(-1, 16, 8, 3)
            q = pool.options(raw, np.tile(Z, (len(raw), 1)))["formula_0.0"]
            logits = pool.net.score(pool.ctx, torch.as_tensor(raw, device=device, dtype=torch.float32))
            probs = logits.float().sigmoid()[..., 1:]
            np.testing.assert_array_equal(combine(probs).cpu().numpy(), q)
            qs.append(q)
            ps.append(probs[..., :5].cpu().numpy())
    return np.concatenate(qs), np.concatenate(vs), np.concatenate(ps), {
        "one": one.signature, "pool": pool.signature}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    import torch
    from eval23 import audit, base, check, live, opportunity, rebuild, save
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch", type=int, default=8)
    a = parser.parse_args()
    check(a.batch > 0 and not a.output.exists(), "batch or existing output")
    a.z, a.p1, old = (Path(os.environ[k]) for k in ("Z", "P1", "OLD"))
    folder = old/"recovery/rebuilt"
    repo = Path(__file__).resolve().parent.parent/"noisemap23-scorer-results"
    receipt = json.loads((repo/"runs.json").read_bytes())
    expected = json.loads((repo/"Dense4096/pool.json").read_bytes())
    meta = receipt["fits"]["Dense4096"]
    rows, prior, _, ci = rebuild.previous(a)
    plans, values = rebuild.read_pool(folder, rows, prior)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    q, v, pred, weights = infer(old, rows, plans, a.batch, device)
    check(weights == meta["weights"] and weights["pool"] == expected["digests"]["Dense4096"]
          and expected["primary"] == "formula_0.0", "Dense4096 weights or readout changed")
    locked = {"Q": sha(q.tobytes()), "factors": sha(pred.tobytes()), "pool": sha(plans.tobytes())}
    for arr in (q, v, pred):
        arr.setflags(write=False)
    verified = {}
    for k, score, field in (("1", v, "z"), ("16", q, "chosen")):
        path = old/"Dense4096"/("live"+k)/"scores.npz"
        verified[k] = path.exists()
        if path.exists():
            check(sha(path.read_bytes()) == meta["live"][k]["scores_sha256"], "live archive changed")
            with np.load(path, allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive["row"], rows)
                np.testing.assert_array_equal(archive["keys"], live.KEYS)
                np.testing.assert_array_equal(archive[field], score.argmax(1).reshape(-1, 2))
    with np.load(folder/"labels.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["row"], rows)
        check(archive["pool"].item() == receipt["pool_sha256"] == locked["pool"], "pool mismatch")
        y = archive["y"]
    check(sha(y.tobytes()) == receipt["labels_sha256"], "labels changed")
    base.validate(y)
    rebuild.match(plans, values, prior, y)
    y = y.reshape(-1, 16, 9)

    def paired(d):
        return ci({k: np.asarray(x, dtype=float).reshape(len(rows), 2) for k, x in d.items()})

    # Verify the entire historical raw panel, including intervals, before attributing anything.
    z = np.tile(Z, (len(q), 1))
    baseline = audit.pool({"raw": q}, y, z)["raw"]
    baseline.update(opportunity({"raw": q}, y, z)["raw"])
    reproduced = paired(baseline)
    reference = expected["levels"][expected["primary"]]
    for k, target in reference.items():
        np.testing.assert_allclose(reproduced[k], target, atol=2e-5, rtol=0, err_msg=k)
    data, subsets, shapley = analyze(q, pred, y)
    metrics = paired(data)
    for k in reference.keys() & metrics.keys():
        np.testing.assert_allclose(metrics[k], reference[k], atol=2e-5, rtol=0, err_msg=k)
    phi = paired(shapley)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    save(a.output, dict(weights=weights, frames=len(rows), keys=live.KEYS, checked_live=verified,
         locked_sha256=locked, labels_sha256=receipt["labels_sha256"], raw_reproduced=reproduced,
         metrics=metrics, subsets={k: paired(d) for k, d in subsets.items()}, shapley_S=phi,
         scope="Diagnostic only. Every non-raw subset uses true factors on all slots, with first-slot "
               "ties. Signed Shapley of selected S, not attainable gains or causes. [mean, low, high] "
               "x100, paired log bootstrap 95%. All rates, loss masses and subset gains use all rows. "
               "Margin is Q1-Q2 in points, [0,1), [1,5), [5,100]. Large loss is regret >=30. "
               "miss90: best S>=90 and winner S<90. rescue: best S>=90 and winner S<60. "
               "all_high_Qlt: every S>=90 slot has predicted Q below the cut. winner_Qlt tests "
               "the selected Q. Thresholds overlap. DDC affects F and W90 only, not the S formula."))
    print({"S": metrics["S"], "oracle_S": metrics["oracle_S"], "shapley_S": phi})


if __name__ == "__main__":
    main()
