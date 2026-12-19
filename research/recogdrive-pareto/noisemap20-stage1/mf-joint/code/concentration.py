"""Log-level sensitivity and pass transitions. Never use scores to adapt a policy."""
from pathlib import Path
import numpy as np
import argparse
from stats import checked, distributions
from held_policy import BASE, ARMS, SEEDS, write_json


def inspect(source, dest, fold):
    main = checked(source, fold)
    z = distributions(BASE / "joint", fold, main)[:, :, -1].argmax(-1)
    logs = main["logs"]
    groups = np.unique(logs)
    out = dict(frames=len(z), logs=len(groups), arms={})
    for j, arm in enumerate(ARMS):
        parts = []
        for i, seed in enumerate(SEEDS):
            curr = checked(source, fold, str(seed) + "-" + arm)
            choose = (
                np.arange(len(z))[:, None],
                np.arange(32)[None, :],
                z[:, i, j, None],
            )

            def select(t):
                x = t["values"]
                return x["R"][choose], x["F"][choose].astype(bool), t["y"][choose]

            a, f, y = select(main)
            b, h, w = select(curr)
            v = dict(
                R=b - a,
                absolute=abs(b - a),
                F=h.astype(float) - f,
                gain_F=h & ~f,
                lost_F=f & ~h,
                gain_score=b * (h & ~f),
                lost_score=a * (f & ~h),
                common=(b - a) * f * h,
                changed_label=(y != w),
                win02=b >= a + 0.02,
                loss02=a >= b + 0.02,
            )
            np.testing.assert_allclose(
                v["R"], v["common"] + v["gain_score"] - v["lost_score"]
            )
            parts.append(v)
        cols = {
            k: np.array(
                [np.mean([p[k][logs == g].mean() for p in parts]) for g in groups]
            )
            for k in parts[0]
        }
        r = cols["R"]
        val = (r.sum() - r) / (len(r) - 1)
        gain = np.maximum(r, 0)
        out["arms"][arm] = dict(
            average={k: float(x.mean()) for k, x in cols.items()},
            positive=int((r > 0).sum()),
            above02=int((r >= 0.02).sum()),
            below02=int((r <= -0.02).sum()),
            median=float(np.median(r)),
            min_leave_one=float(val.min()),
            max_leave_one=float(val.max()),
            largest_share=float(gain.max() / gain.sum()) if gain.sum() > 0 else None,
        )
        o = out["arms"][arm]
        print(
            fold,
            arm,
            o["positive"],
            o["above02"],
            o["below02"],
            *[
                round(100 * o[t], 3)
                for t in ("median", "min_leave_one", "max_leave_one", "largest_share")
            ]
        )
    write_json(dest / (fold + "-variation.json"), out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("dest", type=Path)
    args = ap.parse_args()
    for fold in ["cal", "eval"]:
        inspect(**vars(args), fold=fold)
