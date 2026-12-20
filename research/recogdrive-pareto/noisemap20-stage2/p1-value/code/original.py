"""Check all small-head targets and all fresh predictions against the original V1 path."""
import argparse, json, lzma, os
import multiprocessing as mp
from pathlib import Path
import numpy as np
import score_curve as sc
from audit_cache import check_scores
from swap_router import digest
import one


def plain(item):
    i, p = item
    row = sc.rows[i]
    data = lzma.decompress(sc.replay.retry(lambda: sc.replay.metric(row).read_bytes()))
    v, w, c = sc.replay.sim(data, p, False)
    o = c.ego_state.rear_axle
    x = sc._relative(w, [o.x, o.y, o.heading])
    return v, sc._passed(v), sc.classify(x)


def original(pool, ids, p):
    result = pool.map(plain, zip(ids, p), chunksize=2)
    s, f, y = [np.stack(v) for v in zip(*result)]
    check_scores(s, f)
    return s, f, y


def compare(ref, cur):
    s, f, y = cur
    s0, f0, y0 = ref
    assert s.shape == s0.shape and y.shape == y0.shape
    err = abs(s - s0)
    out = dict(
        calls=int(f.size),
        max_abs=float(err.max()),
        any_difference=int((err > 0).any(-1).sum()),
        F_changes=int((f != f0).sum()),
        execution_changes=int((y != y0).sum()),
    )
    for t in [0.80, 0.90]:
        out["pass_" + str(int(100 * t)) + "_changes"] = int(
            ((f & (s[..., 0] >= t)) != (f0 & (s0[..., 0] >= t))).sum()
        )
    assert out["max_abs"] < 1.0e-6 and all(
        v == 0 for k, v in out.items() if k.endswith("changes")
    ), out
    return out


def validate_fit(pool, folder):
    raw = folder / "proposals.npz"
    measured = folder / "returns.npz"
    with np.load(raw, allow_pickle=False) as d, np.load(
        measured, allow_pickle=False
    ) as t:
        ids = d["ids"]
        np.testing.assert_array_equal(ids, t["ids"])
        for k in ["hidden", "sha", "meta"]:
            np.testing.assert_array_equal(d[k], t[k])
        p = d["plans"]
        v = t["scores"].reshape(len(ids), -1, 7)
        f = t["F"].reshape(len(ids), -1)
        y = t["executed"].reshape(f.shape)
        check_scores(v, f)
    assert p.shape == (len(ids), 16, 8, 3)
    out = compare((v, f, y), original(pool, ids, p))
    out.update(proposals=digest(raw), targets=digest(measured))
    return out


def fresh(pool, work, kind):
    file = work / kind / "fresh.npz"
    with np.load(file, allow_pickle=False) as data:
        a = dict(data)
    names = a["names"].tolist()
    n = len(names)
    rows = a["parts"][:, 0]
    plan = a["plans"].transpose(1, 0, 2, 3, 4).reshape(512, 4 * n, 8, 3)
    re = original(pool, rows, plan)
    if kind == "fresh":
        # The unmodified taskbook evaluates this batch explicitly. Repeat the fast
        # calculation for a per-output check and reconcile the original one.json.
        direct = pool.map(sc.work, zip(rows, plan), chunksize=2)
        test = compare(tuple(np.stack([v[j] for v in direct]) for j in range(3)), re)
    else:
        with np.load(work / "fresh" / "replay.npz") as d:
            assert d["names"].tolist() == names[:7]
            test = compare(
                [d[k] for k in ["score", "F", "y"]],
                [
                    v.reshape(512, n, 4, *v.shape[2:])[:, :7].reshape(
                        512, 28, *v.shape[2:]
                    )
                    for v in re
                ],
            )
    path = file.with_name("replay.npz")
    if path.exists():
        with np.load(path, allow_pickle=False) as v:
            for k, u in zip(["score", "F", "y"], re):
                np.testing.assert_array_equal(v[k], u)
    else:
        with path.open("xb") as stream:
            np.savez(
                stream,
                score=re[0],
                F=re[1],
                y=re[2],
                names=a["names"],
                choices=a["choices"],
                parts=a["parts"],
                keys=a["keys"],
                sha=a["sha"],
            )
    test.update(total_single=int(re[1].size), src=digest(file), replay=digest(path))
    return test


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("work", type=Path)
    a.add_argument("mode", choices=["fit", "fresh", "extended"])
    a.add_argument("--workers", type=int, default=24)
    opt = a.parse_args()
    assert not os.environ.get("CUDA_VISIBLE_DEVICES")
    with mp.get_context("fork").Pool(opt.workers, initializer=sc.replay.init) as pool:
        if opt.mode == "fit":
            out = {
                str(k): validate_fit(pool, opt.work / f"fit-{k}") for k in [16, 2048]
            }
        else:
            out = fresh(pool, opt.work, opt.mode)
    print(out)
    (opt.work / (opt.mode + "-replay.json")).write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
