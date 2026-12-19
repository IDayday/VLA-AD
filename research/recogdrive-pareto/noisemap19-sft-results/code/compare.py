"""Matched source-log bootstrap. Never share the per-scene draws."""
import os, json, argparse
import numpy as np
from pathlib import Path

root = Path(os.environ["P1"])
design = root / "design"
group = np.load(design / "group.npy")
witness = np.load(design / "support.npy")


def per_log(folder, turn):
    d = dict(np.load(folder / "private.npz"))
    use = (d["fold"] == 2) & (d["turn"] == turn)
    ids = d["row"][use]
    g = group[ids]
    w = witness[ids]
    y, f, s, pl = [d[k][use] for k in ("y", "F", "score", "plan")]
    n = len(y)

    def split(x):
        return x[:, :16].reshape(n, 2, 8)

    a, b = split(y), split(f)
    right = (a == np.arange(8)) & b & w[:, None, :]
    counts = right.sum(-1)
    stable = right.all(1).sum(-1)
    m = w.sum(1)
    den = np.maximum(1, m * (m - 1))
    bins = (
        np.identity(8, dtype=bool)[a]
        & b[..., None]
        & w[:, None, :, None]
        & w[:, None, None, :]
    )

    def probability(hist):
        return (hist.sum(-1) ** 2 - (hist**2).sum(-1)) / (den**2)

    h = bins.sum(2)
    p = np.mean([probability(h[:, i]) for i in range(2)], axis=0)
    sp = probability(bins.all(1).sum(1))
    both = (counts * (counts - 1)).mean(1) / den
    pair = stable * (stable - 1) / den
    stats = dict(
        both_correct=both,
        permutation=p,
        excess=both - p,
        stable_pair=pair,
        stable_permutation=sp,
        stable_excess=pair - sp,
    )
    keep = m >= 2

    def by_log(v, mask):
        return {int(j): float(np.mean(v[(g == j) & mask])) for j in np.unique(g[mask])}

    out = {k: by_log(v, keep) for k, v in stats.items()}
    all_rows = np.ones(n, bool)
    matched = (split(pl) == np.arange(8)) & w[:, None, :]
    for k, v in dict(
        F=f[:, 16],
        PDMS=s[:, 16, 0],
        NC=s[:, 16, 1],
        progress=s[:, 16, 3],
        plan_hit=matched.sum((1, 2)) / (m * 2),
        tracked_hit=((a == np.arange(8)) & w[:, None, :]).sum((1, 2)) / (m * 2),
        tracked_F_hit=counts.mean(1) / m,
    ).items():
        out[k] = by_log(v, all_rows)
    for j in range((f.shape[1] - 17) // 64):
        for k in (1, 2, 4, 8, 16, 32, 64):
            sl = slice(17 + j * 64, 17 + j * 64 + k)
            alive = np.identity(8, dtype=bool)[y[:, sl]] & f[:, sl, None]
            found = alive.any(1)
            for name, v in dict(
                classes=found.sum(1),
                outside=(found & ~w).sum(1),
                F=f[:, sl].mean(1),
                witness=(found & w).sum(1) / m,
            ).items():
                out[f"{j}-{k}-{name}"] = by_log(v, all_rows)
    ref = json.loads((folder / "report.json").read_text())[f"2-{turn}"]
    for k in ("both_correct", "permutation", "stable_pair", "stable_permutation"):
        np.testing.assert_allclose(
            np.mean(list(out[k].values())), ref["control"]["paired"][k], atol=1e-10
        )
    return ids, out


def intervals(values):
    result = {}
    for label, v in values.items():
        a = np.asarray([v[k] for k in sorted(v)])
        idx = np.random.default_rng(1957).integers(len(a), size=(10000, len(a)))
        lo, hi = np.quantile(a[idx].mean(1), [0.025, 0.975])
        result[label] = dict(
            logs=len(a), estimate=float(a.mean()), low=float(lo), high=float(hi)
        )
    return result


def compare(paths, turn):
    data = {}
    rows = None
    for name, folder in paths.items():
        ids, vals = per_log(folder, turn)
        if rows is not None:
            np.testing.assert_array_equal(rows, ids)
        rows = ids
        data[name] = vals
    for left, right in [
        ("D0", "B"),
        ("C", "A"),
        ("B", "A"),
        ("D0", "C"),
        ("D0", "neg"),
        ("D0", "IL"),
        ("D10", "D0"),
        ("D128", "B128"),
    ]:
        if left not in data or right not in data:
            continue
        a, b = data[left], data[right]
        data[left + "-" + right] = {
            key: {g: v - b[key][g] for g, v in a[key].items()} for key in a if key in b
        }
    if "D0-B" in data and "C-A" in data:
        a, b = data["D0-B"], data["C-A"]
        keys = ["F", "PDMS", "NC", "progress"] + [x for x in a if x.startswith("0-")]
        data["interaction"] = {
            k: {g: v - b[k][g] for g, v in a[k].items()} for k in keys
        }
    return {name: intervals(metrics) for name, metrics in data.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("models", nargs="+")
    args = ap.parse_args()
    paths = {k: Path(v) for k, v in (x.split("=", 1) for x in args.models)}
    result = {k: compare(paths, i) for i, k in enumerate(["natural", "turn"])}
    args.out.write_text(
        json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n"
    )
