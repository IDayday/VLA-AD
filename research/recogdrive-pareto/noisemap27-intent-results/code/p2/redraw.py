"""Read-only next-key diagnostic. Models fixed at the last update."""

import json

import numpy as np
from budget import base, root, steps
from study import ci_fn, contrasts, features, metrics


def measure(model, signal):
    d = dict(np.load(root.parent / "forced/scores.npz"))
    obs, prior = features("held", d["row"])
    s = dict(np.load(root.parent / "single/scores.npz"))
    np.testing.assert_array_equal(s["row"], d["row"])
    np.testing.assert_array_equal(s["keys"], d["keys"])
    assert list(s["arms"][0]) == ["Dense4096", "off"]
    slot = 0 if model == "D0" else 3
    y = d["y"][:, slot, 2:]
    ci = ci_fn(np.load(base / "group.npy")[d["row"]])
    routes = dict(start=prior.argmax(1), frozen_V=s["z"][:, 0, 0])
    path = root / (model + "-" + signal)
    result = json.loads((path / "result.json").read_bytes())
    for arm in result["arms"]:
        with np.load(path / f"{arm}.npz") as f:
            assert len(f["weights"]) == len(steps)
            x = np.c_[
                np.clip((obs - f["mean"]) / f["sd"], -4, 4) / np.sqrt(obs.shape[1]),
                np.ones(len(obs)),
            ]
            routes[arm] = (np.log(prior) + x @ f["weights"][-1]).argmax(1)
    ans = {}
    for name, z in routes.items():
        value = y[np.arange(len(y)), :, z]
        a = metrics(value, z[:, None])
        a["severe"] = (value[..., 0] < 0.6) & (y[..., 0].max(2) >= 0.9)
        ans[name] = {k: v.mean(1, dtype=float) for k, v in a.items()}
    return dict(
        keys=d["keys"][2:].tolist(),
        levels={k: ci(v) for k, v in ans.items()},
        paired={
            k + " minus " + ref: contrasts(ci, v, ans[ref])
            for k, v in ans.items()
            for ref in ("start", "top3", "iid", "P1", "temp", "frozen_V")
            if k != ref
        },
    )


if __name__ == "__main__":
    results = {m + "-" + s: measure(m, s) for m in ("D0", "neg") for s in ("S", "R")}
    with (root / "redraw.json").open("x") as f:
        json.dump(results, f, indent=1, allow_nan=False)
