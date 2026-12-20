"""Log-paired control and coverage replication, and contrasts of the changes."""

import argparse
import json
from pathlib import Path
import numpy as np
from analyze_pools import GROUP, SUP, part
from contrasts import intervals, digest


def run(root):
    folder = root / "repeat"
    paths = sorted(p.parent for p in folder.glob("*/report.json"))
    data = {}
    sums = {}
    differences = {}
    ref = None
    for loc in paths:
        key = loc.name
        ids, pi, cols = part(loc, 0, count=992)
        if ref is None:
            ref = ids
            g = GROUP[ids]
            use = SUP[ids].sum(1) >= 2
            assert len(set(g)) == 31 and np.unique(g, return_counts=True)[1].min() == 32
            wide = intervals(g)[0]
            paired = intervals(g[use])[0]
        np.testing.assert_array_equal(ref, ids)
        with np.load(loc / "0.npz") as q:
            sha = str(q["sha"])

        def measure(u):
            return {
                k: (
                    np.array((paired if len(x) != len(ref) else wide)(x))
                    / (100.0 if "_classes" in k else 1.0)
                ).tolist()
                for k, x in u.items()
            }

        data[key] = {k: v.astype(float) for k, v in cols.items()}
        sums[key] = dict(
            weights=sha, source=digest(loc / "private.npz"), stats=measure(cols)
        )
    assert "B-128" in data and "D0-128" in data
    for key, q in data.items():
        for other in ("D0-0", "B-0", "D0-128", "B-128", "A-128", "extra-128"):
            if other == key or other not in data:
                continue
            r = data[other]
            differences[key + "_vs_" + other] = measure(
                {k: u - r[k] for k, u in q.items() if k in r}
            )
    if "D0-0" in data and "B-0" in data:
        differences["gain_D0_minus_B"] = measure(
            {
                k: data["D0-128"][k]
                - data["D0-0"][k]
                - data["B-128"][k]
                + data["B-0"][k]
                for k in data["B-0"]
            }
        )
    out = dict(
        frames=len(ref),
        eligible=int(use.sum()),
        logs=int(len(set(g))),
        eligible_logs=int(len(set(g[use]))),
        estimands=sums,
        pairs=differences,
    )
    for k in ("D0-128_vs_B-128", "D0-0_vs_B-0", "D0-128_vs_D0-0", "gain_D0_minus_B"):
        if k in differences:
            print(
                k,
                {
                    n: np.round(r, 3).tolist()
                    for n, r in differences[k].items()
                    if n
                    in (
                        "stable",
                        "stable90",
                        "fixed_F",
                        "fixed_classes90",
                        "fixed_best_R",
                    )
                },
            )
    (root / "repeat.json").write_text(
        json.dumps(out, allow_nan=False, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
