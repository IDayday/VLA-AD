"""Research side only. Export per-epoch bounds on R34 direct retention activity.

Counts batches with at least one nonzero actor_coeff, not gradient or optimizer
magnitudes. Restrict to completed 1330-step G1/G2 epochs. No interim file is
summed, including when several snapshots of an epoch exist on disk.
"""
import csv
import gzip
import json
from pathlib import Path
import sys
import numpy as np

STEPS = 1330


def bounds(s, w):
    """Input [batch,group,6] sums and [batch,group,2] nonnegative weights."""
    b, y = s[..., 2:4], s[..., 4:6]
    possible = ((b+y)*w).sum(-1) > 0
    definite = np.abs(((y-b)*w).sum(-1)) > 1e-12
    # Nested feasible and feasible-high events. If both totals coincide for
    # each of B and Y, every draw in both sets had equal event indicators.
    # A half-integer B total forces at least one per-request reference of
    # (.5,.5) there. Each current draw is (0,0) or (1,1). Thus the path
    # coefficient is nonzero if either weight is positive, even if sums cancel.
    split = ((b[...,0] == b[...,1]) & (y[...,0] == y[...,1]) &
             (b[...,0] % 1 == .5) & (w.sum(-1) > 0))
    return definite | split, possible


def epoch(path, arm, e):
    with gzip.open(path) as f:
        rows = [json.loads(line) for line in f]
    if [r["step"] for r in rows] != list(range((e-1)*STEPS+1, e*STEPS+1)):
        raise ValueError(f"{arm} requires all distinct steps of epoch {e}")
    if any(len(r["sweeps"]) != 1 or r["arm"] != arm for r in rows):
        raise ValueError("R34 single-sweep arm required")
    a = [r["sweeps"][0] for r in rows]
    s = np.array([r["retention"]["sums"] for r in a])
    w = np.array([r["retention"]["lambda_used"] for r in a])
    clip = np.array([r["grad_norm"][0] > 1 for r in a])
    lo, hi = bounds(s, w)
    out = dict(arm=arm, epoch=e, batches=len(rows),
               six_weights_zero=int((w == 0).all((1,2)).sum()),
               nonrouter_clipped=int(clip.sum()))
    for key, v in [("lower",lo),("upper",hi)]:
        out["any_"+key] = int(v.any(1).sum())
        out["cruise_"+key] = int(v[:,0].sum())
        out["cruise_and_clip_"+key] = int((clip & v[:,0]).sum())
    totals = s[:,0].sum(0)
    for k, i in [("draws",0), ("ref_pass",2), ("ref_high",3),
                 ("current_pass",4), ("current_high",5)]:
        out["cruise_"+k] = int(2*totals[i])
    return out


def main(p):
    base = p/"noisemap34-results"/"seed901931"/"training"
    writer = None
    for arm in ("G1","G2"):
        for e in range(1,21):
            path = base/arm/f"epoch{e:02}-{e*STEPS:06}.jsonl.gz"
            if not path.exists():
                continue
            row = epoch(path,arm,e)
            if writer is None:
                writer = csv.DictWriter(sys.stdout,fieldnames=list(row),lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
    if writer is None:
        raise FileNotFoundError("no completed G epochs")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1])
