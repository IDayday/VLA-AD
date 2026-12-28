"""CPU-only census of actual R36 training pilots, one draw per requested intent.

Run with OUT36 and OUT37 set. With no arguments export all shards, otherwise
pass MODEL PART SHARD. Read only the R36 panel and existing score arrays. Each shard
contains additive sums by anonymous panel group. Merge both shards on (part,
group) within each model. Never pool identically numbered cal and rep groups.

The three scopes are the pre-score router's first request, both top requests
together, and all eight requests. Per-scope pilot counts (n) and scene counts
(scenes) have separate denominators. Failure counts overlap by design.
For each available scene, compute a *cross-intent* centering and population
standard deviation over the eight pilots (R32-A scaling rule, different K).
The spread_* vectors sum advantage magnitudes in bins of that scene's PDMS
range. The score_* vectors sum them in bins of each individual pilot's PDMS.
old_pair_* is a separate passive readout of previously generated R36 pairs.
No new samples, policy gradients or estimator quality are measured here.
"""
import argparse
import gzip
import json
import os
from pathlib import Path
import sys

import numpy as np

SCOPES = ("top1", "top2", "all8")
SCORE_BINS = ("[0,.70)", "[.70,.90)", "[.90,.97)", "[.97,1)", "1")
SPREAD_BINS = ("0", "(0,.03)", "[.03,.10)", "[.10,.20)", "[.20,1]")
STD_FLOOR = 1e-6
OLD = ("I","H","N","P","T05","T10","T20","Q")


def old_pairs(arms, scores):
    """Ordered R36 pairs. Shape of each sum is [arm, router rank, first-score bin].
    No maximization, flipping the orientation, or selection by second score.
    """
    s = np.asarray(scores)
    if s.shape != (len(arms), 4, 2, 9) or not np.isfinite(s).all():
        raise ValueError("unexpected R36 archive")
    if set(arms)-set(OLD):
        raise ValueError("unexpected R36 arms")
    a = s.reshape(len(arms), 2, 2, 2, 9)
    y, z = a[..., 0, :], a[..., 1, :]
    b = np.searchsorted(np.array([.7,.9,.97,1.],dtype=y.dtype), y[...,0], side="right")
    masks = np.eye(5)[b]
    diff = z[...,0].astype(float)-y[...,0]
    gates = (z[..., [1,2,4]] < y[..., [1,2,4]]-1e-7).any(-1)
    fields = dict(n=np.ones_like(diff), flat=abs(diff)<=1e-7,
                  up=diff>1e-7, up10=diff>=.1-1e-7, down10=diff<=-.1+1e-7,
                  gain=np.maximum(0.,diff), loss=np.maximum(0.,-diff),
                  worse_safety=gates, same_execution=y[...,8]==z[...,8])
    out = {}
    for k, v in fields.items():
        buf = np.zeros((len(OLD),2,5))
        buf[[OLD.index(name) for name in arms]] = (masks*v[...,None]).sum(2)
        out["old_pair_"+k] = buf
    return out


def counters(pilot_scores, top):
    p, order = np.asarray(pilot_scores), np.asarray(top)
    if (p.ndim != 2 or p.shape[0] != 8 or p.shape[1] < 7 or
            order.shape != (2,) or not np.issubdtype(order.dtype, np.integer) or
            len(set(order.tolist())) != 2 or (order < 0).any() or (order >= 8).any()):
        raise ValueError("expected eight R36 pilots and two distinct router positions")
    p = p[:, :7]
    if not np.isfinite(p).all() or ((p < -1e-7) | (p > 1+1e-7)).any():
        raise ValueError("invalid R36 normalized scores")
    p = np.clip(p, 0., 1.)
    score, nc, dac, progress, ttc, comfort, direction = p.T
    low = score < .90
    fail = (nc < 1) | (dac < 1) | (ttc < 1)
    trigger = fail | low
    bins = np.searchsorted(np.asarray([.70, .90, .97, 1.], dtype=score.dtype),
                           score, side="right")
    masks = np.stack([np.arange(8) == order[0], np.isin(np.arange(8), order),
                      np.ones(8, bool)])
    pilots = dict(n=np.ones(8), score_sum=score, zero=score == 0, fail=fail,
                  low=low, trigger=trigger, low_only=low & ~fail, fail_only=fail & ~low,
                  nc_lt1=nc < 1, dac_lt1=dac < 1, ttc_lt1=ttc < 1,
                  progress_lt1=progress < 1, comfort_lt1=comfort < 1,
                  direction_lt1=direction < 1, progress_sum=progress,
                  low_only_progress=low & ~fail & (progress < 1),
                  low_only_comfort=low & ~fail & (comfort < 1))
    out = {key: masks @ np.asarray(v, float) for key, v in pilots.items()}
    out["score_hist"] = masks @ np.eye(len(SCORE_BINS))[bins]
    out.update(scenes=np.ones(3), any_trigger=out["trigger"] > 0,
               any_failure=out["fail"] > 0, all_trigger=out["trigger"] == out["n"],
               all_ge97=out["score_hist"][:, 3:].sum(1) == out["n"],
               all_full=out["score_hist"][:, 4] == out["n"],
               any_full=out["score_hist"][:, 4] > 0,
               mixed_trigger=(out["trigger"] > 0) & (out["trigger"] < out["n"]))
    # All eight cross-intent draws are real. Group-constant scores generate
    # exactly zero mass, including when summation would incur roundoff.
    s = score.astype(float)
    span = float(np.ptp(s))
    centered = s - s.mean() if span else np.zeros_like(s)
    sd = float(np.sqrt(np.mean(centered ** 2)))
    scaled = centered / max(sd, STD_FLOOR)
    # Account for one rounding unit in subtraction at the bin thresholds.
    eps = np.finfo(score.dtype).eps
    j = 0 if not span else 1 + int(np.searchsorted([.03, .10, .20], span + eps, side="right"))
    group = np.eye(len(SPREAD_BINS))[j]
    out.update(spread_scenes=group, spread_sd_sum=group*sd,
               spread_all_ge97=group*float((bins >= 3).all()),
               spread_any_trigger=group*float(trigger.any()))
    for name, u in (("raw_abs", abs(centered)), ("std_abs", abs(scaled)),
                    ("raw_sq", centered**2), ("std_sq", scaled**2)):
        out["spread_"+name] = group*u.sum()
        out["score_"+name] = np.bincount(bins, weights=u, minlength=len(SCORE_BINS))
    return {k: np.asarray(v, dtype=float) for k, v in out.items()}


def collect(model, part, shard):
    import panel36
    rows, logs = panel36.task_rows(panel36.read(), part, shard)
    groups = {}
    present = 0
    for row, log in zip(rows, logs):
        bucket = groups.setdefault(int(log), dict(present=0, missing=0, sums={}))
        try:
            f = np.load(panel36.private_row(model, int(row)), allow_pickle=False)
        except FileNotFoundError:
            bucket["missing"] += 1
            continue
        with f:
            values = counters(f["pilot_scores"], f["top"])
            if "scores" in f.files and "arms" in f.files:
                values.update(old_pairs(f["arms"], f["scores"]))
        present += 1
        bucket["present"] += 1
        sums = bucket["sums"]
        for name, v in values.items():
            sums[name] = sums.get(name, 0.) + v
    by_log = [dict(group=g, present=b["present"], missing=b["missing"],
                   sums={k: v.tolist() for k, v in b["sums"].items()})
              for g, b in sorted(groups.items())]
    return dict(schema="r37-census-v1", model=model, part=part, shard=shard,
                rows=len(rows), present=present, missing=len(rows)-present,
                scopes=SCOPES, score_bins=SCORE_BINS, spread_bins=SPREAD_BINS, old_pair_arms=OLD,
                scale="cross_intent_8_population_std", std_floor=STD_FLOOR,
                by_log=by_log)


def export(model, part, shard):
    payload = collect(model, part, shard)
    folder = Path(os.environ["OUT37"])/"public/census"
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder/f"{model}-{part}-{shard}.json.gz"
    tmp = dest.with_suffix(f".{os.getpid()}.tmp")
    encoded = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()
    tmp.write_bytes(gzip.compress(encoded, mtime=0))
    tmp.replace(dest)


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent/"noisemap36-boundary"))
    import panel36
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", choices=panel36.CHECKPOINTS)
    parser.add_argument("part", nargs="?", choices=panel36.PARTS)
    parser.add_argument("shard", nargs="?", type=int, choices=range(panel36.SHARDS))
    a = parser.parse_args()
    if a.model is None:
        for model in panel36.CHECKPOINTS:
            for part in panel36.PARTS:
                for shard in range(panel36.SHARDS):
                    export(model, part, shard)
    elif a.part is None or a.shard is None:
        parser.error("pass MODEL PART SHARD or omit all three")
    else:
        export(a.model, a.part, a.shard)


if __name__ == "__main__":
    main()
