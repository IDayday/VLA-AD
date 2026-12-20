"""Post-hoc single-plan contrasts by frozen D0 request and support. No inference reads this."""

import json
from pathlib import Path
import argparse
import os
import numpy as np
from contrasts import intervals
from analyze_pools import SUP, GROUP, P1


def loss(s):
    # 1 - V1 = missed gate + losses among the remaining samples
    gate = s[..., 1] * s[..., 2]
    u = np.stack(
        [
            1 - gate,
            5 * gate * (1 - s[..., 3]) / 12,
            5 * gate * (1 - s[..., 4]) / 12,
            2 * gate * (1 - s[..., 5]) / 12,
        ],
        axis=-1,
    )
    np.testing.assert_allclose(1 - u.sum(-1), s[..., 0], atol=1e-6)
    return u


def calculate(folder, fold, a, b):
    with np.load(folder / f"D0-0-{fold}-metrics.npz") as q:
        z = q["z"]
        ids = q["ids"]
        keys = q["keys"]
    with (
        np.load(folder / f"{a}-{fold}-metrics.npz") as p,
        np.load(folder / f"{b}-{fold}-metrics.npz") as q,
    ):
        for cur in (p, q):
            np.testing.assert_array_equal(cur["ids"], ids)
            np.testing.assert_array_equal(cur["keys"], keys)
            if str(a if cur is p else b).split("-")[0] in ("D0", "extra", "replay"):
                np.testing.assert_array_equal(cur["z"], z)
        left = p["score"]
        right = q["score"]
    assert (np.load(P1 / "design/split.npy")[ids] == 1).all()
    m = np.load(Path(os.environ["QROOT"]) / "table/support.npy")[ids].astype(bool)
    assert not (m & ~SUP[ids].astype(bool)).any()
    g = GROUP[ids]
    ci, avg = intervals(g)
    high = m[np.arange(len(ids)), z]
    full = SUP[ids, z].astype(bool)
    logs = np.unique(g)
    level = {"high": high, "full_only": full & ~high, "unobserved": ~full}
    category = {
        "stop": z == 0,
        "cruise": z == 1,
        "accelerate": z == 2,
        "decelerate": z == 3,
        "turn_or_shift": z >= 4,
    }
    shift = loss(right) - loss(left)
    delta = left[..., 0] - right[..., 0]
    changes = dict(
        pdms=delta,
        F=left[..., 7] - right[..., 7],
        progress=left[..., 3] - right[..., 3],
        gate_term=shift[..., 0],
        progress_term=shift[..., 1],
        ttc_term=shift[..., 2],
        comfort_term=shift[..., 3],
        matches_left=left[..., 7] * (left[..., 8] == z[:, None]),
        matches_right=right[..., 7] * (right[..., 8] == z[:, None]),
    )

    def summarize(mask):
        if not mask.any():
            return None
        eligible = np.unique(g[mask])
        fields = {k: ci(v * mask[:, None]) for k, v in changes.items()}
        np.testing.assert_allclose(
            fields["pdms"][0],
            sum(v[0] for k, v in fields.items() if k.endswith("_term")),
            atol=1.0e-4,
        )
        # Conditional means use the same per-log frame weights as the overall estimate.
        weights = avg(mask).mean()
        rows = {k: 100 * fields[k][0] / weights for k in fields}
        return dict(
            count=int(mask.sum()),
            logs=len(eligible),
            weight=ci(mask),
            contribution=fields,
            conditional=rows,
        )

    total = summarize(np.ones(len(ids), bool))
    data = {}
    for k, group in (("support", level), ("request", category)):
        cells = {m: summarize(x) for m, x in group.items()}
        for key in changes:
            assert (
                abs(
                    sum(
                        d["contribution"][key][0]
                        for d in cells.values()
                        if d is not None
                    )
                    - total["contribution"][key][0]
                )
                < 1.0e-8
            )
        data[k] = cells
    return dict(frames=len(ids), logs=len(logs), total=total, **data)


def run(work):
    folder = work / "eval"
    pairs = [
        ("D0-0", "B-0"),
        ("D0-128", "D0-0"),
        ("D0-128", "B-128"),
        ("D0-192", "B-192"),
        ("D0-128", "A-128"),
        ("VR-128", "B-160"),
        ("refresh-128", "B-192"),
        ("replay-128", "D0-128"),
        ("extra-128", "D0-128"),
        ("replay-128", "extra-128"),
    ]
    out = {}
    for a, b in pairs:
        if not all(
            (folder / f"{name}-{fold}-metrics.npz").exists()
            for name in (a, b)
            for fold in (0, 1)
        ):
            continue
        r = [calculate(folder, k, a, b) for k in (0, 1)]
        out[f"{a}_vs_{b}"] = r
        for rec in r:
            if a == "D0-128" and b == "B-128":
                print(
                    rec["frames"],
                    {
                        k: round(v[0], 2)
                        for k, v in rec["total"]["contribution"].items()
                        if k.endswith("_term")
                    },
                )
                for field in ("support", "request"):
                    print(
                        {
                            k: (
                                v["count"],
                                round(v["contribution"]["pdms"][0], 2),
                                round(v["contribution"]["progress_term"][0], 2),
                            )
                            for k, v in rec[field].items()
                            if v
                        }
                    )
    (work / "witness.json").write_text(
        json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
