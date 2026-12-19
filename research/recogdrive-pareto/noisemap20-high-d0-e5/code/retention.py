"""Decompose fixed requests without re-training or re-ranking."""
from pathlib import Path
import json, sys, numpy as np
from comparison import p, qroot, reference, filtered, g, intervals


def rows(a, b, j):
    mask = (a["turn"] == j) & (a["fold"] == 2)
    idx = a["row"][mask]
    l = g[idx]
    w = reference[idx]
    h = filtered[idx]
    assert not (h & ~w).any()
    state = []
    for d in (a, b):
        correct = d["y"][mask, :16].reshape(-1, 2, 8) == np.arange(8)
        ok = d["F"][mask, :16].reshape(-1, 2, 8)
        pdms = d["score"][mask, :16, 0].reshape(-1, 2, 8)
        # Four mutually exclusive outcomes in the same frame, request and noise key.
        state.append(
            np.where(~ok, 0, np.where(~correct, 1, np.where(pdms < 0.8, 2, 3)))
        )
    out = {}

    def table(s):
        return {
            name: func(s).mean(1)
            for name, func in [
                ("pass", lambda x: x > 0),
                ("correct_F", lambda x: x > 1),
                ("correct_F_low", lambda x: x == 2),
                ("correct_F_80", lambda x: x == 3),
            ]
        }

    def summarize(k, valid):
        if not valid.any():
            return
        n = valid.sum(1)
        log_values = {}
        for tag, s in zip(("full", "high"), state):
            log_values[tag] = {}
            for m, x in table(s).items():
                mean = (x * valid).sum(1) / np.maximum(n, 1)
                log_values[tag][m] = {
                    int(t): float(mean[(l == t) & (n > 0)].mean())
                    for t in np.unique(l[n > 0])
                }
        x, y = log_values.values()
        log_values["high_minus_full"] = {
            m: {t: v[t] - x[m][t] for t in v} for m, v in y.items()
        }
        mat = np.bincount(
            (state[0] * 4 + state[1]).transpose(0, 2, 1)[valid].ravel(), minlength=16
        ).reshape(4, 4)
        assert mat.sum() == 2 * valid.sum()
        out[k] = dict(
            requests=int(valid.sum()),
            frames=int((n > 0).sum()),
            logs=len(np.unique(l[n > 0])),
            matrix=mat.tolist(),
            **{tag: intervals(v) for tag, v in log_values.items()},
        )

    for key, condition in [("all", w), ("kept", h), ("lost", w & ~h)]:
        summarize(key, condition)
        for i in range(8):
            summarize(f"{key}_{i}", condition & (np.arange(8) == i))
    return out


if __name__ == "__main__":
    e = int(sys.argv[1])
    old = p / "epoch1/D0" if e == 1 else p / f"curves/{e}/D0-19"
    new = qroot / f"curves/{e}/D0-19"
    a, b = [dict(np.load(k / "private.npz")) for k in [old, new]]
    for k in ["row", "turn", "fold"]:
        np.testing.assert_array_equal(a[k], b[k])
    result = {k: rows(a, b, j) for j, k in enumerate(["natural", "turn"])}
    Path(sys.argv[2]).write_text(
        json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n"
    )
