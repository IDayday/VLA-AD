"""Cluster-paired summaries. Only aggregate cells leave the evaluation machine."""
import argparse
import json
import os
import hashlib
from pathlib import Path
import numpy as np


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def intervals(group):
    logs, ix = np.unique(group, return_inverse=True)
    n = len(logs)
    draw = np.random.default_rng(1957).integers(n, size=(10000, n))

    def means(x):
        a = np.asarray(x, float).reshape(len(ix), -1).mean(1)
        return 100 * np.bincount(ix, weights=a) / np.bincount(ix)

    def ci(x):
        a = means(x)
        return [float(a.mean()), *np.quantile(a[draw].mean(1), [0.025, 0.975]).tolist()]

    return ci, means


def analyze(src, fold):
    group = np.load(Path(os.environ["P1"]) / "design/group.npy")
    v = src / f"scored-{fold}.npz"
    d = np.load(v)
    ids = d["ids"]
    names = d["names"].tolist()
    s = d["score"]
    z = d["z"]
    ci, means = intervals(group[ids])
    assert len(ids) == [256, 992][fold] and len(set(group[ids])) == [13, 31][fold]
    assert s.shape == (len(ids), 6, len(d["keys"]), 9)
    assert (
        s[..., 7].astype(bool) == (s[..., [1, 2, 4, 5, 6]] >= 0.999999).all(-1)
    ).all()
    assert (
        np.max(
            np.abs(
                s[..., 0]
                - s[..., 1]
                * s[..., 2]
                * (5 * s[..., 3] + 5 * s[..., 4] + 2 * s[..., 5])
                / 12
            )
        )
        < 1e-6
    )
    result = dict(
        epoch=int(d["epoch"]),
        rows=len(ids),
        logs=len(set(group[ids])),
        keys=d["keys"].tolist(),
        source=digest(v),
        weight=str(d["sha"]),
        policies={},
        paired={},
    )
    metrics = {}
    for j, n in enumerate(names):
        y = s[:, j]
        pdms, nc, dac, p, ttc, c, ddc, f, actual = np.moveaxis(y, -1, 0)
        stats = dict(
            PDMS=pdms,
            F=f,
            R=f * pdms,
            NC=nc,
            DAC=dac,
            TTC=ttc,
            comfort=c,
            DDC=ddc,
            progress=p,
            F90=f * (pdms >= 0.9),
            Flow=f * (pdms < 0.8),
        )
        if (z[:, j] >= 0).all():
            m = actual == z[:, j, None]
            stats.update(
                match=m,
                M=f * m,
                MP=f * m * p,
                correct_R=f * m * pdms,
                wrong_R=f * ~m * pdms,
                change=(z[:, j] != z[:, 0])[:, None],
            )
        metrics[n] = {k: v.astype(float) for k, v in stats.items()}
        result["policies"][n] = {k: ci(a) for k, a in metrics[n].items()}
        result["policies"][n]["PDMS_by_key"] = [ci(v)[0] for v in pdms.T]
    for name in ["B", "FullFP", "VR", "MatchFloor", "MatchOnly"]:
        for base in (
            ["D0", "VR", "FullFP", "B", "MatchOnly"] if name == "MatchFloor" else ["D0"]
        ):
            a, b = metrics[name], metrics[base]
            paired = {k: ci(v - b[k]) for k, v in a.items() if k in b}
            paired["lost_F"] = ci(b["F"] * (1 - a["F"]))
            paired["gained_F"] = ci((1 - b["F"]) * a["F"])
            if "M" in a and "M" in b:
                paired["lost_M"] = ci(b["M"] * (1 - a["M"]))
                paired["gained_M"] = ci((1 - b["M"]) * a["M"])
            paired["log_counts"] = {
                k: [int((v > 0).sum()), int((v == 0).sum()), int((v < 0).sum())]
                for k in ["PDMS", "F", "M", "MP"]
                if k in a and k in b
                for v in [means(a[k] - b[k])]
            }
            result["paired"][name + "_vs_" + base] = paired
    return result


def run(root):
    r = [analyze(root, i) for i in (0, 1)]
    with np.load(root / "scored-0.npz") as a, np.load(root / "scored-1.npz") as b:
        g = np.load(Path(os.environ["P1"]) / "design/group.npy")
        assert not set(g[a["ids"]]) & set(g[b["ids"]])
    for v in r:
        print("rows", v["rows"], "PDMS F M MP R change")
        for n, x in v["policies"].items():
            print(
                n,
                *[
                    round(x[k][0], 2) if k in x else "-"
                    for k in ["PDMS", "F", "M", "MP", "R", "change"]
                ],
            )
        for name in ("MatchFloor_vs_D0", "MatchFloor_vs_B", "MatchFloor_vs_FullFP"):
            x = v["paired"][name]
            print(
                name,
                [
                    (k, np.round(x[k], 2).tolist())
                    for k in ["PDMS", "F", "M", "MP"]
                    if k in x
                ],
            )
    out = root / "contrasts.json"
    out.write_text(json.dumps(r, indent=2, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
