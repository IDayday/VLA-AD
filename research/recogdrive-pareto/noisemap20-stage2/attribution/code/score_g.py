"""Original replay, plus a recheck of the complete 50-epoch baseline at frozen requests."""

import argparse
import json
from pathlib import Path
import numpy as np
from audit import validate
from generator_table import P1, digest, sha
from boundary import replay_original, flags
from freeze import order, ROUTES
from export_bridge import checkpoint


def baseline(h, j, v):
    folder = [P1 / "curves/50/D0-19", P1 / "grpo/pilot/repeat/D0-0"][j]
    assert (
        sha(folder / "private.npz")
        == json.loads((h / "frozen/index.json").read_bytes())[j]["baseline"]
    )
    parts = []
    for i in range(16):
        with np.load(folder / f"{i}.npz") as a:
            parts.append((a["row"], a["p"], a["pi"]))
    indices, plans, pi = [np.concatenate(xs) for xs in zip(*parts)]
    ix = order(indices, v["ids"])
    np.testing.assert_array_equal(pi[ix], v["pi"])
    with np.load(h / f"outcomes-{j}.npz") as d:
        cols = [d["names"].tolist().index(t) for t in ROUTES]
        np.testing.assert_array_equal(v["ids"], d["ids"])
        np.testing.assert_array_equal(v["route"], d["z"][:, cols])
        direct = d["p"][:, cols]
    return plans[ix], direct


def check(folder, j, v, weights, world, probe):
    cols = ["p", "direct", "index"]
    records = []
    for k in range(world):
        path = folder / f"part-{j}-{k}.npz"
        with np.load(path) as r:
            ix = r["index"]
            assert r["code"] == sha(Path(__file__).with_name("deploy_g.py"))
            assert r["weights"] == weights and int(r["world"]) == world
            assert r["control"] == digest(v["control"][ix]) and r["route"] == digest(
                v["route"][ix]
            )
            np.testing.assert_array_equal(v["ids"][ix], r["ids"])
            records.append([r[tag] for tag in cols])
    p, d, idx = [np.concatenate(xs) for xs in zip(*records)]
    assert np.isfinite(p).all() and np.isfinite(d).all()
    ix = idx.argsort()
    np.testing.assert_array_equal(idx[ix], np.arange(16 if probe else len(v["ids"])))
    return p[ix], d[ix]


def evaluate(h, arm, e, world, workers, probe):
    dest = h / "g19" / ("eval-probe" if probe else "eval") / str(e) / arm
    dest.mkdir(parents=True, exist_ok=True)
    if e == 50:
        assert arm == "G50"
        weights = checkpoint("D0", 50)[1]
    else:
        assert arm in ("G0", "G1", "G2") and e in (55, 60)
        file = h / "g19/train" / arm / f"epoch{e}.ckpt"
        weights = sha(file)
        assert weights == json.loads(file.with_suffix(".json").read_bytes())["sha"]
    frozen = json.loads((h / "frozen/index.json").read_bytes())
    widths = json.loads((h / "width.json").read_bytes())
    out = []
    for j in range(2):
        target = dest / f"score-{j}.npz"
        original = h / "frozen" / f"panel-{j}.npz"
        assert sha(original) == frozen[j]["frozen"]
        with np.load(original) as src:
            v = dict(src)
        if e == 50 and not probe:
            pool, d = baseline(h, j, v)
        else:
            pool, d = check(dest, j, v, weights, world, probe)
        n = len(pool)
        ids = v["ids"][:n]
        k = len(v["keys"])
        assert pool.shape == (n, 145, 8, 3) and d.shape == (n, 3, k, 8, 3)
        z = v["route"][:n]
        for a, b in ((1, 0), (2, 1), (2, 0)):
            same = z[:, a] == z[:, b]
            np.testing.assert_allclose(d[same, a], d[same, b], atol=1e-6, rtol=0)
        plans = np.concatenate([pool, d.reshape(n, 3 * k, 8, 3)], 1)
        if target.exists():
            with np.load(target) as t:
                assert (
                    t["code"] == sha(__file__)
                    and t["source"] == digest(plans)
                    and t["weights"] == weights
                )
                np.testing.assert_array_equal(t["ids"], ids)
                y = t["y"]
        else:
            y, geo = replay_original(ids, plans, workers)
            validate(y[..., :7], y[..., 7].astype(bool), y[..., 8])
            near = flags(geo, widths["width"])
            if e == 50:
                np.testing.assert_allclose(
                    y[:, :145], v["baseline"][:n], rtol=1e-6, atol=1e-5
                )
                np.testing.assert_allclose(
                    y[:, 145:].reshape(n, 3, k, 9), v["direct"][:n], rtol=0, atol=1e-6
                )
            with target.with_suffix(".tmp").open("wb") as outp:
                np.savez(
                    outp,
                    ids=ids,
                    y=y,
                    geo=geo,
                    near=near,
                    source=digest(plans),
                    weights=weights,
                    code=sha(__file__),
                    frozen=sha(original),
                )
            target.with_suffix(".tmp").replace(target)
        report = dict(
            frames=n,
            logs=len(set(v["logs"][:n])),
            keys=v["keys"].tolist(),
            score_file=sha(target),
            weights=weights,
            frozen=sha(original),
            calls_direct=n * 3 * k,
            calls_control=n * 16,
            calls_solo=n,
            calls_coverage=n * 128,
            generated=n * (145 + 3 * k) if probe or e != 50 else 0,
            replayed=n * (145 + 3 * k),
        )
        if e == 50:
            report.update(
                max_delta_base=float(abs(y[:, :145] - v["baseline"][:n]).max()),
                max_delta_direct=float(
                    abs(y[:, 145:].reshape(n, 3, k, 9) - v["direct"][:n]).max()
                ),
            )
        print(arm, e, j, n, report["replayed"], flush=True)
        out.append(report)
    (dest / "scores.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("h", type=Path)
    a.add_argument("arm")
    a.add_argument("e", type=int)
    a.add_argument("--world", type=int, default=8)
    a.add_argument("--workers", type=int, default=16)
    a.add_argument("--probe", action="store_true")
    evaluate(**vars(a.parse_args()))
