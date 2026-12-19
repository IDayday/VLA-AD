"""Audit the actual 200-epoch schedule and separate progress loss from other terms."""
import os, sys, json
from pathlib import Path
import numpy as np


def read(d, k):
    return np.load(d / (k + ".npy"), mmap_mode="r")


full = Path(os.environ["P1"]) / "design"
table = Path(os.environ["QROOT"]) / "table"
high = Path(os.environ["HIGH"])
score = read(high.parent, "v1")
source = read(full, "select19")
current = read(table, "select")
rows = np.flatnonzero(read(full, "split") == 0)
kept = np.diff(read(high, "offset"))[rows] > 0
y = read(full, "label")


def metrics(v):
    a, counts = np.unique(v, return_counts=True)
    w = counts / counts.sum()
    s = score[a].astype(float)
    pdms, nc, dac, ep, ttc, comfort, ddc = s.T
    gate = nc * dac
    vals = np.column_stack(
        (
            pdms,
            ep,
            1 - gate,
            gate * (1 - ep) * 5 / 12,
            gate * (1 - ttc) * 5 / 12,
            gate * (1 - comfort) * 2 / 12,
        )
    )
    np.testing.assert_allclose(vals[:, 0] + vals[:, 2:].sum(1), 1.0, atol=1.0e-6)
    cols = [
        "PDMS",
        "progress",
        "gate_loss",
        "progress_loss",
        "ttc_loss",
        "comfort_loss",
    ]

    def stats(w):
        mass = w.sum()
        return (
            dict(rows=int(mass), **dict(zip(cols, (w / mass) @ vals))) if mass else None
        )

    return dict(
        all=stats(counts), classes=[stats(counts * (y[a] == i)) for i in range(8)]
    )


if __name__ == "__main__":
    result = {}
    for label, x in [("full", source), ("high", current)]:
        result[label] = dict(
            table=metrics(x), common=metrics(x[:, kept]), epoch1=metrics(x[0])
        )
    out = Path(sys.argv[1])
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print({k: v["common"]["all"] for k, v in result.items()})
