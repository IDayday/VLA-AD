"""Aggregate paired natural-frame contrasts over complete private runs."""
import argparse
import json
from pathlib import Path
import numpy as np


def compare(a, b, logs, seed=191930, n=4000):
    """a,b shape [seed,frame]. Paired crossed seed/log bootstrap, log-equal."""
    _, g = np.unique(logs, return_inverse=True)
    diff = np.asarray(a) - np.asarray(b)
    if diff.ndim != 2 or diff.shape[1] != len(g) or not np.isfinite(diff).all():
        raise ValueError("incomplete paired samples")
    x = np.array([np.bincount(g, weights=v) / np.bincount(g) for v in diff])
    rng = np.random.default_rng(seed)
    r, c = x.shape
    ws = rng.multinomial(r, np.full(r, 1 / r), n) / r
    wl = rng.multinomial(c, np.full(c, 1 / c), n) / c
    boot = ((ws @ x) * wl).sum(1)
    return dict(mean=float(x.mean()), by_seed=x.mean(1).tolist(),
                interval=np.quantile(boot, [.025, .975]).tolist())


def summary(paths):
    def read(path):
        return json.loads(path.read_text())
    configs = [read(p / "options.json") for p in paths]
    cfg = configs[0]
    if len({c["seed"] for c in configs}) != len(configs):
        raise ValueError("Duplicate seeds")
    if any({k: c[k] for k in c if k != "seed"} !=
           {k: cfg[k] for k in cfg if k != "seed"} for c in configs):
        raise ValueError("Only the seed may vary")
    arms = cfg["arms"].split(",")
    ref = dict(np.load(paths[0] / "eval.npz"))
    data = {}
    for p in paths:
        a = dict(np.load(p / "eval.npz"))
        for key in ("group", "natural"):
            np.testing.assert_array_equal(a[key], ref[key])
        for arm in arms:
            data[p, arm] = dict(np.load(p / arm / "per_frame.npz"))
    def diff(a, b, key, other=None):
        x = np.stack([data[p, a][key] for p in paths])
        y = np.stack([data[p, b][other or key] for p in paths])
        if not np.array_equal(np.isfinite(x), np.isfinite(y)):
            raise ValueError("Mismatched denominators")
        use = ref["natural"] & np.isfinite(x).all(0)
        if not use.any():
            return {"frames": 0, "mean": None}
        g = ref["group"][use]
        return dict(frames=int(use.sum()), logs=len(set(g)), **compare(x[:, use], y[:, use], g))
    out = dict(seeds=[c["seed"] for c in configs], contrasts={}, allocation={})
    for a, b in [("multi", "gt"), ("intent", "multi"), ("prior", "multi"),
                 ("joint", "intent"), ("joint", "prior"), ("balanced", "joint"),
                 ("balanced", "intent"), ("balanced", "c2")]:
        if a in arms and b in arms:
            out["contrasts"][a+"-"+b] = {
                k: diff(a, b, k) for k in ("hit", "pair", "single_PDMS", "single_F", "single_NC",
                                           "uniform_coverage", "uniform_best_zero_if_empty")}
    if cfg["budgets"]:
        for arm in arms:
            for alt in ("singleclass", "top3"):
                out["allocation"][arm+"-uniform-minus-"+alt] = {
                    k: diff(arm, arm, "uniform_"+k, alt+"_"+k)
                    for k in ("classes", "coverage", "best_zero_if_empty", "F", "NC")}
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path, nargs="+")
    print(json.dumps(summary(parser.parse_args().runs), indent=2, allow_nan=False))
