"""Paired v2 summaries from complete private runs. Stdout contains only aggregates.

Keys are repeated measures within one frame; frames share a source log.
A single-seed interval resamples source logs only. No independent test claim.
"""
import argparse
from functools import lru_cache
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from probe_v1 import metrics

ARMS = ("c2", "intent", "center", "scene", "retain", "equal", "quality")
COMPARISONS = [("intent", "c2"), ("center", "intent"), ("scene", "center"),
               ("retain", "scene"), ("equal", "retain"), ("quality", "equal"),
               ("quality", "retain"), ("quality", "scene"),
               ("quality", "intent")] + [(arm, "c2") for arm in ARMS[2:]]
IDS = np.arange(8)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compute(t, c2, support):
    grid = t[:, :, 1:9, 1:]
    vals = {}
    for prefix, groups in [("", IDS), ("long_", IDS[:4]), ("lateral_proxy_", IDS[4:])]:
        mask = support & np.isin(IDS, groups)
        q, stable = metrics(grid, mask)
        for k in ("hit", "pair", "stable_pair", "stable_hit"):
            vals[prefix+k] = q[k]
        vals[prefix+"stable_two"] = np.where(mask.sum(1) >= 2, (stable >= 2).astype(float), np.nan)
        if not prefix:
            vals.update({k: q[k] for k in ("net", "F", "PDMS", "NC")})
    one, base = t[:, :, 0], c2[:, :, 0]
    good = lambda a: (a[:, :, 3] == 1) & (a[:, :, 4] >= .90)
    old, now = good(base), good(one)
    vals.update(kept=(old & now).mean(1), lost=(old & ~now).mean(1),
                gained=(~old & now).mean(1), single_success=now.mean(1),
                single_F=one[:, :, 3].mean(1), single_PDMS=one[:, :, 4].mean(1),
                single_NC=one[:, :, 5].mean(1), zero=(one[:, :, 4] == 0).mean(1))
    req, got, _, f, score, nc = np.moveaxis(t[:, :, 9:], -1, 0)
    valid = f.astype(bool)
    covered = (valid[..., None] & (got[..., None] == IDS)).any(axis=2)
    m = support.sum(1)
    cov = (covered & support[:, None, :]).sum(2).mean(1)
    vals.update(uniform_coverage=np.divide(cov, m, out=np.full(len(m), np.nan), where=m > 0),
                uniform_classes=covered.sum(2).mean(1),
                uniform_matched=(valid & (req == got)).mean((1, 2)),
                uniform_strict_any=(valid & (req == got) & (score >= .90)).any(2).mean(1),
                uniform_any=valid.any(2).mean(1), uniform_F=f.mean((1, 2)),
                uniform_NC=nc.mean((1, 2)), uniform_mean=score.mean((1, 2)),
                uniform_best_zero_if_empty=np.where(valid, score, 0.).max(2).mean(1))
    return vals


@lru_cache(maxsize=48)
def weights(n, repeats, stream):
    rng = np.random.default_rng(19631 + stream)
    return rng.multinomial(n, np.full(n, 1/n), repeats) / n


def summarize(x, logs, repeats, raw=False):
    # One row per training seed, NOT per (seed,key).
    use = np.isfinite(x[0])
    require(np.array_equal(np.isfinite(x), np.broadcast_to(use, x.shape)), "Unpaired denominators")
    if not use.any():
        return dict(frames=0, logs=0, mean=None, interval=None)
    g = np.unique(logs[use], return_inverse=True)[1].ravel()
    means = np.stack([np.bincount(g, weights=row[use]) / np.bincount(g) for row in x])
    s, n = means.shape
    out = dict(frames=len(g), logs=n, mean=float(means.mean()),
               by_seed=means.mean(1).tolist(), interval=None)
    if raw:
        out["raw_numerators_by_seed"] = x[:, use].sum(1).astype(int).tolist()
    if n >= 2:
        # Independent seed and log multiplicities, common to both treatment arms.
        ws, wg = weights(s, repeats, 0), weights(n, repeats, 1)
        boot = np.einsum("bs,sl,bl->b", ws, means, wg, optimize=False)
        out["interval"] = np.quantile(boot, [.025, .975]).tolist()
    return out


def report(paths, repeats=4000):
    configs = [json.loads((p / "options.json").read_text()) for p in paths]
    seeds = [c.pop("seed") for c in configs]
    require(len(set(seeds)) == len(seeds), "A training seed may only appear once")
    cfg = configs[0]
    require(all(c == cfg for c in configs), "Only training seed may vary")
    arms = cfg["arms"].split(",")
    require(arms[0] == "c2" and len(set(arms)) == len(arms) and set(arms) <= set(ARMS),
            "Invalid arm list")
    data = {a: [] for a in arms}
    ref = None
    for path in paths:
        with np.load(path / "eval.npz", allow_pickle=False) as a:
            meta = {k: a[k] for k in ("natural", "group", "scene", "support")}
            prob = a["prob"]
        n = len(meta["group"])
        require(n > 0 and all(meta[k].shape == (n,) for k in ("scene", "natural", "group"))
                and len(np.unique(meta["scene"])) == n and meta["support"].shape == (n, 8)
                and meta["support"].dtype == meta["natural"].dtype == np.dtype(bool),
                "Inconsistent scene IDs or support metadata")
        require(prob.shape == (n, 8) and np.all(prob >= 0) and np.allclose(prob.sum(1), 1),
                "Invalid router probabilities")
        if ref is None:
            ref = meta
        require(all(np.array_equal(ref[k], meta[k]) for k in ref),
                "Eval order, source logs, natural stratum or witness classes differ")
        for arm in arms:
            t = np.load(path / arm / "trace.npy", allow_pickle=False)
            require(t.shape == (n, 2, 25, 6) and np.isfinite(t).all()
                    and np.isin(t[..., :3], IDS).all() and np.isin(t[..., 3], [0, 1]).all()
                    and (t[:, :, 1:9, 0] == IDS).all()
                    and (t[:, :, 9:, 0] == np.repeat(IDS, 2)).all()
                    and (t[:, :, 0, 0] == prob.argmax(1)[:, None]).all(),
                    "Unexpected trace layout, keys, request order or router mismatch")
            if arm == "c2":
                c2 = t
                if path == paths[0]:
                    baseline = t[..., 1:]
                require(np.allclose(baseline, t[..., 1:], atol=1e-5, rtol=1e-6),
                        "C2 executed outputs differ between paired runs")
            vals = compute(t, c2, meta["support"])
            with np.load(path / arm / "frames.npz", allow_pickle=False) as stored:
                expected = {k for k in vals if not k.startswith("uniform_")} - {
                    "single_success", "long_stable_two", "lateral_proxy_stable_two"}
                require(expected <= set(stored.files), "Incomplete v2 frame record")
                for k in vals.keys() & set(stored.files):
                    require(vals[k].shape == stored[k].shape and np.allclose(
                        vals[k], stored[k], atol=1e-8, rtol=1e-6, equal_nan=True),
                        f"Recomputed metric disagrees with private frame record for {arm}/{k}")
            data[arm].append(vals)
    out = dict(settings=cfg, seeds=seeds, bootstrap=repeats, interval_unit="seed x source log")
    for stratum, use in [("natural", ref["natural"]), ("turn_only", ~ref["natural"])]:
        if not use.any():
            continue
        logs = ref["group"][use]
        cells, paired, results = {}, {}, {}
        for arm in arms:
            cells[arm] = {k: np.stack([run[k][use] for run in data[arm]]) for k in data[arm][0]}
            results[arm] = {k: summarize(v, logs, repeats, k.endswith("stable_two"))
                            for k, v in cells[arm].items()}
        for a, b in COMPARISONS:
            if a in cells and b in cells:
                diff = paired[a+"-"+b] = {}
                for k, x in cells[a].items():
                    y = cells[b][k]
                    require(np.array_equal(np.isfinite(x), np.isfinite(y)), "Different arm denominators")
                    diff[k] = summarize(x-y, logs, repeats)
        out[stratum] = dict(frames=len(logs), logs=len(np.unique(logs)), arms=results, contrasts=paired)
    return out


def self_test():
    with TemporaryDirectory() as name:
        paths = [Path(name) / str(seed) for seed in (19, 37)]
        n = 5
        support = np.zeros((n, 8), bool)
        support[0, :2] = True
        support[1, 4:6] = True
        support[2, 1] = True
        def write(p, order):
            np.savez(p / "eval.npz", group=[0, 0, 1, 1, 2], scene=order, natural=IDS[:n] < 4,
                     support=support, prob=np.full((n, 8), .125))
        for seed, p in enumerate(paths):
            p.mkdir()
            write(p, np.arange(n))
            (p / "options.json").write_text(json.dumps(dict(seed=seed, arms=",".join(ARMS))))
            for arm in ARMS:
                d = p / arm
                d.mkdir()
                t = np.zeros((n, 2, 25, 6))
                t[..., 3:] = 1.
                t[:, :, 1:9, 0] = IDS
                t[:, :, 9:, 0] = np.repeat(IDS, 2)
                if arm == "c2":
                    base = t
                else:
                    t[..., 1] = t[..., 0]
                    t[0, :, 0, 4] = 0.
                    if seed == 1:
                        t[0, 1, 1:9, 3] = 0.
                np.save(d / "trace.npy", t)
                np.savez(d / "frames.npz", **compute(t, base, support))
        obj = report(paths, 100)
        json.dumps(obj, allow_nan=False)
        natural = obj["natural"]
        s = natural["arms"]["scene"]
        assert s["stable_two"]["raw_numerators_by_seed"] == [2, 1]
        assert s["stable_two"]["frames"] == 2 and s["long_pair"]["frames"] == 1
        assert s["lateral_proxy_hit"]["frames"] == 1 and s["hit"]["frames"] == 3
        assert s["lost"]["mean"] == .25 and s["uniform_coverage"]["mean"] == 1
        assert natural["contrasts"]["intent-c2"]["stable_two"]["mean"] == .75
        write(paths[-1], [1, 0, 2, 3, 4])
        try:
            report(paths, 100)
        except ValueError as error:
            assert "order" in str(error)
        else:
            raise AssertionError("Mismatched within-log frame order was silently accepted")
    print("report_v2 CPU checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path, nargs="*")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif not args.runs:
        parser.error("Supply completed v2 run directories")
    else:
        print(json.dumps(report(args.runs), indent=2, allow_nan=False))
