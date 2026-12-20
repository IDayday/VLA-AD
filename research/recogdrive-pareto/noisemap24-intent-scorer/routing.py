"""Fixed-pool diagnostics. The only model decisions here are functions of Q and V.

Q is computed on all 16 before applying masks. A post-hoc mask cannot measure
the effect of re-decoding, scoring shorter sequences, or reallocating samples.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

Z = np.repeat(np.arange(8), 2)
COUNTS = (1, 2, 3, 4, 8)


def summarize(q, v, y):
    """Return per-decision fractions for two slots per request, in request order.

    'winners' keeps the Q-best slot of each request. 'vM' keeps both slots of
    the M highest V requests. 'flat' is the same number of slots ranked by Q.
    Oracle values are derived from held outcomes only, never used to choose.
    """
    q, v, y = (np.asarray(x, dtype=np.float64) for x in (q, v, y))
    if (q.ndim != 2 or q.shape[1] != 16 or not len(q) or v.shape != (len(q), 8)
            or y.shape != (len(q), 16, 9) or not all(np.isfinite(x).all() for x in (q, v, y))):
        raise ValueError("want finite [N,16], [N,8], [N,16,9]")
    s, f, actual = y[..., 0], y[..., 7], y[..., 8]
    if (s.min() < 0 or s.max() > 1.000001 or not np.isin(f, [0, 1]).all()
            or not np.isin(actual, np.arange(8)).all()):
        raise ValueError("invalid S, F or executed request")
    i = np.arange(len(q))
    chosen = q.argmax(1)
    winners = 2*np.arange(8) + q.reshape(-1, 8, 2).argmax(2)
    np.testing.assert_array_equal(winners[i, q[i[:, None], winners].argmax(1)], chosen)
    order_v = np.argsort(-v, axis=1, kind="stable")
    order_q = np.argsort(-q, axis=1, kind="stable")
    rank_v = order_v.argsort(axis=1)
    w = (f == 1) & (actual == Z)
    w90 = w & (s >= .90)
    supply = w90.any(1)
    top = s.max(1)
    delivered = s[i, chosen]
    kept = s[i[:, None], winners].max(1)
    lost = top-kept
    cover = w90[i[:, None], winners].any(1)
    result = dict(S=delivered, oracle_S=top, regret=top-delivered, winners_oracle=kept,
                  local_loss=lost, global_loss=kept-delivered,
                  winners_keep1=lost <= .01+1e-7, winners_keep3=lost <= .03+1e-7,
                  winners_lost_W90=supply & ~cover, supply_W90=supply,
                  winners_minus_flat8=kept-s[i[:, None], order_q[:, :8]].max(1))
    np.testing.assert_allclose(result["local_loss"] + result["global_loss"],
                               result["regret"], atol=1e-8)
    for z in range(8):
        mask = Z==z
        j = winners[:,z]
        # Denominators are all rows, or both slots, never just successful predictions.
        post = s[i,j]
        best = s[:,mask].max(1)
        result.update({f"request{z}_"+k:value for k,value in dict(
            executed=(actual[:,mask]==z).mean(1), W=w[:,mask].mean(1),
            W90_available=w90[:,mask].any(1), selected=(chosen//2==z),
            best=best, local_delivery=post, within=best-post,
            high_overestimate=(q[i,j]>=.9)&(post<.6),
            V_bias=v[:,z]-s[:,mask].mean(1),
            Q_winner_bias=q[i,j]-post).items()})
    for m in COUNTS:
        mask = rank_v[:, Z] < m
        j = np.where(mask, q, -np.inf).argmax(1)
        best = np.where(mask, s, -np.inf).max(1)
        ref = s[i[:, None], order_q[:, :2*m]].max(1)
        passed = (mask & w90).any(1)
        picked = s[i, j]
        gap = top-best
        stats = dict(S=picked, delta=picked-delivered, oracle=best, prune_loss=gap,
                     rerank_loss=best-picked, keep1=gap <= .01+1e-7, keep3=gap <= .03+1e-7,
                     lost_W90=supply & ~passed, remaining_miss_W90=passed & ~w90[i, j],
                     W90=w90[i, j], W=w[i, j], F=f[i, j], WS=w[i, j]*picked,
                     flat_oracle=ref, vs_flat_oracle=best-ref,
                     changed=(chosen != j), lost90=(top >= .90) & (best < .90))
        result.update({f"v{m}_{k}": val for k, val in stats.items()})
    np.testing.assert_array_equal(result["v8_S"], delivered)
    return {k: np.asarray(x, dtype=float) for k, x in result.items()}


def infer(old, rows, plans, batch, device):
    import torch
    from eval23 import Decision, Frames
    model = old/"Dense4096"
    one, pool = (Decision(model, k, device) for k in (1, 16))
    frames = Frames(os.environ["FEATURE_LOCAL"], os.environ["NAV8"])
    q, v = [], []
    for start in range(0, len(rows), batch):
        tokens, state = [torch.stack(a) for a in zip(*(frames(r) for r in rows[start:start+batch]))]
        v.append(one.bind(tokens, state).v.cpu().numpy().repeat(2, axis=0))
        pool.bind(tokens.repeat_interleave(2, 0), state.repeat_interleave(2, 0))
        raw = plans[start:start+batch].reshape(-1, 16, 8, 3)
        q.append(pool.options(raw, np.tile(Z, (len(raw), 1)))[pool.rule+"_0.0"])
    return np.concatenate(q), np.concatenate(v), {"one": one.signature, "pool": pool.signature}


def main():
    import torch
    from eval23 import rebuild, base, save, check, live
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch", type=int, default=8)
    a = parser.parse_args()
    check(a.batch > 0, "batch")
    a.z, a.p1, old = (Path(os.environ[k]) for k in ("Z", "P1", "OLD"))
    folder = old/"recovery/rebuilt"
    repo = Path(__file__).resolve().parent.parent/"noisemap23-scorer-results"
    receipt = json.loads((repo/"runs.json").read_bytes())
    expected = json.loads((repo/"Dense4096/pool.json").read_bytes())
    meta = receipt["fits"]["Dense4096"]
    rows, prior, _, ci = rebuild.previous(a)
    plans, values = rebuild.read_pool(folder, rows, prior)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    q, v, weights = infer(old, rows, plans, a.batch, device)
    check(weights == meta["weights"] and weights["pool"] == expected["digests"]["Dense4096"],
          "Dense4096 weights changed")
    verified_live = {}
    for k, score, field in (("1", v, "z"), ("16", q, "chosen")):
        path = old/"Dense4096"/("live"+k)/"scores.npz"
        verified_live[k] = path.exists()
        if path.exists():
            check(hashlib.sha256(path.read_bytes()).hexdigest() == meta["live"][k]["scores_sha256"],
                  "live archive changed")
            with np.load(path, allow_pickle=False) as f:
                np.testing.assert_array_equal(f["row"], rows)
                np.testing.assert_array_equal(f["keys"], live.KEYS)
                np.testing.assert_array_equal(f[field], score.argmax(1).reshape(-1, 2))
    with np.load(folder/"labels.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(f["row"], rows)
        check(f["pool"].item() == receipt["pool_sha256"] == hashlib.sha256(plans.tobytes()).hexdigest(),
              "pool mismatch")
        y = f["y"]
    check(hashlib.sha256(y.tobytes()).hexdigest() == receipt["labels_sha256"], "labels changed")
    base.validate(y)
    rebuild.match(plans, values, prior, y)
    per_key = summarize(q, v, y.reshape(-1, 16, 9))
    stats = ci({k:x.reshape(len(rows), 2) for k, x in per_key.items()})
    level = expected["levels"][expected["primary"]]
    for key, target in (("S","S"), ("regret","regret"), ("oracle_S","oracle_S"),
                        ("v8_W90","W90"), ("v8_W","W"), ("v8_F","F"), ("v8_WS","WS")):
        np.testing.assert_allclose(stats[key], level[target], atol=2e-5, rtol=0)
    save(a.output, dict(weights=weights, frames=len(rows), keys=live.KEYS, checked_live=verified_live,
         scope="Fixed 16-slot Q context. Independent one.pt ranks requests. No resampling. "
               "All arrays are log-weighted means and paired log bootstrap 95% intervals, x100. "
               "lost_W90 denominators include all scene-key pairs.", metrics=stats))
    print({k:stats[k] for k in ("S","winners_oracle","local_loss","global_loss","v1_delta","v3_delta")})


if __name__ == "__main__":
    main()
