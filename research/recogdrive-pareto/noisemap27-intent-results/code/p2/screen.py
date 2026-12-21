"""Cross the two correlation choices with a common dev readout, without fitting."""

import json

import numpy as np
from budget import base, root, src
from study import ci_fn, contrasts, metrics


def run(model):
    d = dict(np.load(src / "pool" / model / "scored.npz"))
    ref = np.load(src / "pool/D0/scored.npz")
    np.testing.assert_array_equal(d["row"], ref["row"])
    y = d["y"][128:]
    r = ref["pi"][128:].argmax(1)
    ci = ci_fn(np.load(base / "group.npy")[d["row"][128:]])
    n = len(r)
    i = np.arange(n)
    ans = {}
    for corr in ("shared", "independent"):
        for test in ("shared", "independent"):
            snapshots = []
            for shift in range(32):
                # Each round uses eight screens and four disjoint confirmations.
                k = (np.arange(16) + shift) % 32
                scores = (
                    y[:, k[0], :, 0]
                    if corr == "shared"
                    else y[:, k[:8], np.arange(8), 0]
                )
                scores = scores.copy()
                scores[i, r] = -1
                c = scores.argmax(1)
                win = y[i[:, None], k[8:12], c[:, None], 0].mean(1) > y[
                    i[:, None], k[8:12] if test == "shared" else k[12:16], r[:, None], 0
                ].mean(1)
                z = np.where(win, c, r)
                result = metrics(y[i, 32:, z], z[:, None])
                snapshots.append(
                    {m: v.mean(1) for m, v in result.items()} | dict(switched=win)
                )
            ans[corr + "-" + test] = {
                k: np.mean([s[k] for s in snapshots], axis=0) for k in snapshots[0]
            }
    refname = "independent-independent"
    print(model, {k: v["S"][0] for k, v in ((name, ci(u)) for name, u in ans.items())})
    return dict(
        levels={k: ci(u) for k, u in ans.items()},
        vs_independent={k: contrasts(ci, u, ans[refname]) for k, u in ans.items()},
    )


if __name__ == "__main__":
    result = {m: run(m) for m in ("D0", "neg")}
    with (root / "screen.json").open("x") as f:
        json.dump(result, f, indent=1)
