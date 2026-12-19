"""Read private epoch-50 caches, export only paired log-level summaries.

Pool needs numpy.  Panel also needs the original NAVSIM V1 scoring environment.
No fitting, no generation, no writes to the input directories. Run without -O.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent / "noisemap20-stage1"


def summary(rows, logs):
    # Each column has the same scene denominator, including failures.
    g = np.unique(logs)
    a = np.column_stack([v.reshape(len(logs), -1).mean(1) for v in rows.values()])
    assert np.isfinite(a).all()
    x = np.stack([a[logs == k].mean(0) for k in g])
    ix = np.random.default_rng(1957).integers(len(g), size=(10000, len(g)))
    # Multiplicity matrix avoids constructing [10000,logs,metrics].
    w = np.array([np.bincount(t, minlength=len(g)) for t in ix]) / len(g)
    ci = np.quantile(w @ x, [0.025, 0.975], axis=0)
    return dict(zip(rows, (np.vstack([x.mean(0), ci]).T * 100).tolist()))


def validate(s, f, y):
    assert s.shape == f.shape + (7,) and y.shape == f.shape
    assert np.isfinite(s).all() and np.isin(y, range(8)).all()
    np.testing.assert_array_equal(f, (s[..., [1, 2, 4, 5, 6]] >= 0.999999).all(-1))
    np.testing.assert_allclose(s[..., 0] * f, (7 + 5 * s[..., 3]) / 12 * f, atol=1e-6)


def four(v, z):
    # v: scene x two independent evaluation streams x request x draw
    assert v.ndim == 4 and v.shape[1] == 2 and z.shape == (len(v),)
    i, k = np.arange(len(v))[:, None], np.arange(2)[None, :]
    mu = v.mean(-1)
    a = mu[i, k, z[:, None]]
    b = mu.max(-1)
    c = v[i, k, z[:, None]].max(-1)
    d = v.max((2, 3))
    cross = mu[i, k, mu[:, ::-1].argmax(-1)]
    r, t = (b - a + d - c) / 2, (c - a + d - b) / 2
    np.testing.assert_allclose(r + t, d - a, atol=1e-9)
    return dict(native=a, best_request_mean=b, native_best_draw=c, all_best=d,
                request_first=b-a, draw_first=c-a, interaction=d-b-c+a,
                request_avg=r, draw_avg=t, other_key=cross, other_key_gain=cross-a)


def delivered(s, f, h, z):
    # Look at residual progress *within actual successful deliveries of z*.
    i, k = np.arange(len(s))[:, None], np.arange(2)[None, :]
    select = (i, k, z[:, None])
    ok = (f & h)[select]
    ep = s[..., 3][select]
    best = np.where(ok, ep, 0).max(-1, keepdims=True)
    gap = ok * (1 - ep) * (5 / 12)
    observed = ok * (best - ep) * (5 / 12)
    left = ok * (1 - best) * (5 / 12)
    np.testing.assert_allclose(gap, observed + left, atol=1e-8)
    return dict(pass_hit=ok, no_delivery=~ok.any(-1), pass_hit_EP_loss=gap,
                same_delivered_EP_room=observed, remaining_EP_loss=left)


def pool_report(s, f, y, z, logs):
    validate(s, f, y)
    h = y == np.arange(8)[None, None, :, None]
    a = s[..., 0]
    result = {}
    for name, v in [("S", a), ("R", a*f), ("matched_R", a*f*h),
                    ("matched_90", (a >= .90) & f & h)]:
        result[name] = summary(four(v.astype(float), z), logs)
    result["delivered"] = summary(delivered(s, f, h, z), logs)
    return result


def pool(src, routes):
    path = src / "scored.npz"
    meta = json.loads((ROOT / "p2-allocation/50/checks.json").read_text())["D0"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == meta["file"]
    with np.load(path, allow_pickle=False) as d:
        np.testing.assert_array_equal(d["keys"], [239, 91, 137])
        assert d["score"].shape == (384, 3, 8, 16, 7)
        m = d["fold"] == 2
        logs, ids = d["log"][m], d["idx"][m]
        assert m.sum() == len(np.unique(ids)) == 256 and len(np.unique(logs)) == 13
        s = d["score"][m, 1:].astype(float)
        f, y = d["F"][m, 1:].astype(bool), d["y"][m, 1:]
        z = d["pi"][m].argmax(1)
    result = {"D0": pool_report(s, f, y, z, logs)}
    a = json.loads((ROOT / "p2-allocation/50/eval-D0-D0.json").read_text())
    base = a["levels"]["top1"]
    other = a["upper"]["chosen_by_other_key"]
    for k, v in [("native", base["R"]), ("best_request_mean", other["self_selected"]),
                 ("native_best_draw", base["feasible_best_zero_empty"]),
                 ("all_best", base["full_best"]), ("other_key", other["other_key"])]:
        np.testing.assert_allclose(result["D0"]["R"][k][0], 100*v["mean"], atol=1e-5)
    if routes:
        with np.load(routes, allow_pickle=False) as d:
            row, fold, turn = d["parts"].T
            ix = np.flatnonzero((fold == 2) & (turn == 0))
            ix = ix[np.argsort(row[ix])]
            np.testing.assert_array_equal(row[ix], ids)
            names = d["names"].tolist()
            chosen = d["choices"][:, ix]
            np.testing.assert_array_equal(chosen[names.index("D0")], z)
            for name in ("FullFP", "FullR", "D0hr"):
                req = chosen[names.index(name)]
                assert np.isin(req, range(8)).all()
                result[name] = pool_report(s, f, y, req.astype(int), logs)
    return result


def paired(old, new, logs):
    # Same frame and noise. Keep crossing cells in the original denominator.
    s0, f0, h0 = old
    s1, f1, h1 = new
    d = s1 - s0
    table = dict(delta_S=d, delta_R=s1*f1-s0*f0,
                 delta_hit_S=s1*h1-s0*h0, delta_miss_S=s1*(~h1)-s0*(~h0),
                 delta_hit_R=s1*f1*h1-s0*f0*h0, delta_miss_R=s1*f1*(~h1)-s0*f0*(~h0),
                 delta_pass_hit=(f1 & h1)*1.0-(f0 & h0)*1.0,
                 fail_loss_saved=(1-s0)*(~f0)-(1-s1)*(~f1),
                 pass_progress_loss_saved=(1-s0)*f0-(1-s1)*f1)
    np.testing.assert_allclose(table["fail_loss_saved"] + table["pass_progress_loss_saved"],
                               d, atol=1e-9)
    for label, a, b in [("hit", h0, h1), ("pass", f0, f1), ("pass_hit", h0 & f0, h1 & f1)]:
        total = np.zeros_like(d)
        for u in range(2):
            for v in range(2):
                cell = (a == u) & (b == v)
                tag = f"{label}_{u}{v}"
                table[tag + "_mass"] = cell
                table[tag + "_delta_S"] = d*cell
                total += d*cell
        np.testing.assert_allclose(total, d, atol=1e-9)
    return summary(table, logs)


def panel(src, workers):
    # larger.py retained plans but only summarized their original replay.
    # Re-score just FullFP and FullR (3968 trajectories), without regenerating.
    from original import sc, original
    import test_panel as test
    ids, logs = test.design()
    info = json.loads((ROOT / "p1-transfer/50/panel.json").read_text())
    extra = json.loads((ROOT / "p1-transfer/50/larger.json").read_text())
    assert info["names"] == list(test.NAMES) and info["keys"] == list(test.KEYS)
    assert len(ids) == 992 and len(np.unique(logs)) == 31
    with np.load(src / "private.npz", allow_pickle=False) as d:
        np.testing.assert_array_equal(ids, d["ids"])
        pool = {k: tuple(d[t][j] for t in ["s", "F", "y", "z"])
                for j, k in enumerate(test.NAMES) if k in ("D0", "D0hr", "D0freq", "V", "VR")}
    with mp.get_context("fork").Pool(workers, initializer=sc.replay.init) as procs:
        for name in ("FullFP", "FullR"):
            with np.load(src / "large" / name / "D0.npz", allow_pickle=False) as d:
                np.testing.assert_array_equal(ids, d["ids"])
                np.testing.assert_array_equal(d["keys"], test.KEYS)
                assert int(d["epoch"]) == 50 and d["sha"].item() == info["checkpoint"]["D0"]
                assert d["p"].shape == (992, 2, 8, 3)
                pool[name] = (*original(procs, ids, d["p"]), d["z"])
    outcomes, result = {}, {}
    for name, (scores, f, y, z) in pool.items():
        validate(scores, f, y)
        assert np.isin(z, range(8)).all()
        h = y == z[:, None]
        s = scores[..., 0].astype(float)
        f = f.astype(bool)
        outcomes[name] = s, f, h
        block = (extra["comparisons"]["D0"] if name.startswith("Full") else info["summary"])
        level = block["models"][name]["level"]
        for k, v in dict(PDMS=s, F=f, hit=h, feasible_hit=h & f, R=s*f).items():
            np.testing.assert_allclose(v.mean(), level[k][0], atol=1e-7)
        keep = z == pool["D0"][3]
        np.testing.assert_allclose(scores[keep], pool["D0"][0][keep], atol=1e-6, rtol=0)
        np.testing.assert_array_equal(y[keep], pool["D0"][2][keep])
    for name in outcomes:
        if name != "D0":
            result[name] = paired(outcomes["D0"], outcomes[name], logs)
    return result


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("assertions must be enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["pool", "panel"])
    parser.add_argument("src", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--routes", type=Path)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.output.exists() or (args.mode == "panel" and args.routes):
        parser.error("use a new output and specify --routes only with pool")
    data = pool(args.src, args.routes) if args.mode == "pool" else panel(args.src, args.workers)
    payload = json.dumps(data, indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as f:
        f.write(payload + "\n")
