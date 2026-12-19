"""Score each rollout once with full geometry. Repeat the compact path for validation."""
import argparse, os, json, time
from pathlib import Path
import numpy as np
import multiprocessing as mp
from export_bridge import KEYS, MODELS, ROOT, QROOT, checkpoint, file_sha, cohort
from original import sc, original, compare


def score(work, name, epoch, world, workers):
    assert not os.environ.get("CUDA_VISIBLE_DEVICES")
    t0 = time.monotonic()
    src = work / name
    ids = cohort()
    rows = []
    hashes = []
    sha = checkpoint(name, epoch)[1]
    for rank in range(world):
        file = src / f"part{rank:02d}.npz"
        hashes.append(file_sha(file))
        with np.load(file, allow_pickle=False) as d:
            assert d["epoch"] == epoch and d["world"] == world and d["name"] == name
            assert d["sha"] == sha and d["code"] == file_sha(
                Path(__file__).with_name("export_bridge.py")
            )
            np.testing.assert_array_equal(d["ids"], ids[rank::world])
            np.testing.assert_array_equal(d["keys"], KEYS)
            rows.append(dict(d))
    order = np.argsort(np.concatenate([r["ids"] for r in rows]))

    def join(k):
        return np.concatenate([r[k] for r in rows])[order]

    idx = join("ids")
    np.testing.assert_array_equal(idx, np.sort(ids))
    g = sc.group[idx]
    tokens = np.load(Path(os.environ["NAV8"]) / "tokens.npy")[idx]
    assert all(sc.rows[i]["token"] == tok for i, tok in zip(idx, tokens))
    f = np.load(Path(os.environ["NAV8"]) / "split.npy")[idx]
    assert sorted(np.unique(f, return_counts=True)[1]) == [128, 256]
    eps = join("eps")
    assert len(np.unique(eps)) == len(ids)
    pi = join("pi")
    assert pi.shape == (384, 8) and np.isfinite(pi).all() and pi.min() >= 0
    np.testing.assert_allclose(pi.sum(1), 1.0, rtol=1.0e-5)
    folder = (
        (QROOT if name == "High" else ROOT)
        / "curves"
        / str(epoch)
        / ("D0-19" if name == "High" else name + "-19")
    )
    with np.load(folder / "private.npz") as old:
        ix = np.flatnonzero(old["turn"] == 0)
        ix = ix[np.argsort(old["row"][ix])]
        np.testing.assert_array_equal(idx, old["row"][ix])
        np.testing.assert_array_equal(f, old["fold"][ix])
        orig = old["pi"][ix]
        err = abs(orig - pi).max()
        assert err < 1.0e-6
    p = join("p").reshape(384, 384, 8, 3)
    assert np.isfinite(p).all()
    unbatched = np.concatenate([q["checks"] for q in rows])
    assert len(unbatched) == 8 * world
    with mp.get_context("fork").Pool(workers, initializer=sc.replay.init) as pool:
        start = time.monotonic()
        ref = original(pool, idx, p)
        split = time.monotonic()
        fast = pool.map(sc.work, zip(idx, p), chunksize=1)
        end = time.monotonic()
    s, fmask, y = ref
    parity = compare(ref, tuple(np.stack(v) for v in list(zip(*fast))[:3]))
    assert parity["calls"] == 147456
    assert np.isin(y, range(8)).all()
    destination = src / "scored.npz"
    with destination.with_suffix(".tmp").open("wb") as out:
        np.savez(
            out,
            idx=idx,
            log=g,
            token=tokens,
            fold=f,
            eps=eps,
            pi=pi,
            keys=KEYS,
            score=s.reshape(384, 3, 8, 16, 7),
            F=fmask.reshape(384, 3, 8, 16),
            y=y.reshape(384, 3, 8, 16),
        )
    destination.with_suffix(".tmp").replace(destination)
    metrics = dict(
        name=name,
        epoch=epoch,
        checkpoint=sha,
        shards=hashes,
        keys=KEYS,
        frames=len(ids),
        world=world,
        code=rows[0]["code"].item(),
        zero=int((s[..., 0] == 0).sum()),
        checks=parity,
        scalar_tests=len(unbatched),
        max_plan_abs=float(unbatched.max()),
        max_pi_abs=float(err),
        file=file_sha(destination),
        elapsed=[float(x["total"]) for x in rows],
        compute=[float(x["compute"]) for x in rows],
        cpu_seconds=dict(
            original=split - start, duplicate=end - split, total=time.monotonic() - t0
        ),
    )
    (src / "scored.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n"
    )
    print(name, metrics["cpu_seconds"], metrics["checks"])


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("work", type=Path)
    a.add_argument("name", choices=MODELS)
    a.add_argument("epoch", type=int)
    a.add_argument("--world", type=int, default=8)
    a.add_argument("--workers", type=int, default=28)
    score(**vars(a.parse_args()))
