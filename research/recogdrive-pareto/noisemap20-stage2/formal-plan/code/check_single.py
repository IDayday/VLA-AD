"""Verify fused post-training deployment with actual stored direct actions at the two SFT starts."""

from pathlib import Path
import argparse
import numpy as np
import json
import os
import hashlib
import multiprocessing as mp

P = Path(os.environ["P1"]) / "value-study"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def old(model, epoch, j):
    if j == 0:
        f = P / str(epoch) / "extended/fresh.npz"
        with np.load(f) as v:
            ids = v["parts"]
            keep = (ids[:, 1] == 2) & (ids[:, 2] == 0)
            k = v["names"].tolist().index(model)
            return (
                ids[keep, 0],
                v["choices"][k, keep],
                v["plans"][k, keep],
                v["keys"],
                sha(f),
            )
    f = (
        P
        / "transfer"
        / str(epoch)
        / ("large/FullR/D0.npz" if model == "FullR" else "D0.npz")
    )
    with np.load(f) as v:
        return v["ids"], v["z"], v["p"], v["keys"], sha(f)


def verify(src, model, epoch, j, pool):
    from label import execute

    ids, z, p, keys, stamp = old(model, epoch, j)
    f = src / "eval" / f"{model}-0-{j}.npz"
    with np.load(f) as v:
        assert str(v["code"]) == sha(Path(__file__).with_name("single_result.py"))
        np.testing.assert_array_equal(ids, v["ids"])
        np.testing.assert_array_equal(z, v["z"])
        np.testing.assert_array_equal(keys, v["keys"])
        e = np.abs(p - v["plans"])
        assert e.shape == (len(ids), len(keys), 8, 3) and e.max() < 0.001
        raw = v["plans"]
        check = v["checks"]
        reference = str(v["sha"])
        selector = str(v["selector"])
    with np.load(f.with_name(f"{model}-0-{j}-metrics.npz")) as v:
        assert str(v["source"]) == sha(f)
        np.testing.assert_array_equal(ids, v["ids"])
        np.testing.assert_array_equal(z, v["z"])
        new = v["score"]
    again = np.stack(
        pool.map(execute, zip(ids, np.concatenate((p, raw), 1)), chunksize=4)
    )
    base, recheck = np.split(again, 2, axis=1)
    np.testing.assert_allclose(recheck, new, atol=1e-6, rtol=0)
    np.testing.assert_array_equal(recheck[..., 7:], new[..., 7:])
    diff = np.abs(new - base)
    return dict(
        epoch=epoch,
        model=model,
        frames=len(ids),
        calls=int(len(ids) * len(keys)),
        keys=keys.tolist(),
        changed_requests=int(0),
        plan_max=float(e.max()),
        single_check_max=float(max(check)),
        max_error=diff.max((0, 1)).tolist(),
        changed_f=int((diff[..., 7] > 0).sum()),
        changed_label=int((diff[..., 8] > 0).sum()),
        changed_threshold=[
            int(((base[..., 0] >= k) != (new[..., 0] >= k)).sum()) for k in (0.8, 0.9)
        ],
        mean_abs=float(diff[..., 0].mean()),
        over_limit=int((diff[..., :7] >= 0.001).any(-1).sum()),
        replay_max=float(abs(new - recheck).max()),
        original=stamp,
        check=sha(f),
        checkpoint=reference,
        selector=selector,
    )


if __name__ == "__main__":
    from label import replay

    ap = argparse.ArgumentParser()
    ap.add_argument("parent", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--workers", type=int, default=9)
    a = ap.parse_args()
    data = []
    with mp.get_context("fork").Pool(a.workers, initializer=replay.init) as pool:
        for subdir, model, epoch in [("numerics", "D0", 50), ("dry100", "FullR", 100)]:
            for j in (0, 1):
                v = verify(a.parent / subdir, model, epoch, j, pool)
                data.append(v)
                print(
                    model,
                    j,
                    v["plan_max"],
                    v["max_error"],
                    v["changed_threshold"],
                    flush=True,
                )
    a.dest.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
