"""Replay without participation in request selection and pair by independent source logs."""
import argparse
import itertools
import multiprocessing as mp
from pathlib import Path
import numpy as np
from test_panel import KEYS, NAMES, design, shift
from original import sc, original, compare
from followup import write
import one


def score(src, epoch, workers):
    ids, g = design()
    f, h, offset = shift(epoch)
    loaded = {}
    for name in NAMES:
        with np.load(src / (name + ".npz"), allow_pickle=False) as a:
            assert (
                a["epoch"] == epoch
                and a["name"] == name
                and a["p"].shape == (len(ids), len(KEYS), 8, 3)
            )
            np.testing.assert_array_equal(a["ids"], ids)
            np.testing.assert_array_equal(a["keys"], KEYS)
            np.testing.assert_allclose(a["offset"], offset, rtol=1.0e-10, atol=1.0e-10)
            if name in ["IL", "A", "B"]:
                assert (a["z"] == -1).all() and a["raw"].size == 0
            else:
                assert a["raw"].shape == (len(ids), 8) and np.isfinite(a["raw"]).all()
                logits = a["raw"] + (offset.astype("f") if name.endswith("freq") else 0)
                np.testing.assert_array_equal(a["z"], logits.argmax(1))
            loaded[name] = dict(a)
    hashes = {k: str(v["sha"]) for k, v in loaded.items()}
    for k in ["D0", "D10"]:
        assert hashes[k] == hashes[k + "freq"]
        np.testing.assert_array_equal(loaded[k]["raw"], loaded[k + "freq"]["raw"])
        np.testing.assert_array_equal(loaded[k + "hr"]["raw"], loaded["High"]["raw"])
    checks = {}
    for names in [("D0", "D0hr", "D0freq", "V", "VR"), ("D10", "D10hr", "D10freq")]:
        for a, b in itertools.combinations(names, 2):
            pair = loaded[a]["z"] == loaded[b]["z"]
            err = abs(loaded[a]["p"][pair] - loaded[b]["p"][pair]).max(initial=0)
            assert err < 1.0e-5
            checks[a + "_" + b] = dict(frames=int(pair.sum()), max_error=float(err))
    z = np.stack([loaded[k]["z"] for k in NAMES])
    p = np.concatenate([loaded[k]["p"] for k in NAMES], axis=1)
    with mp.get_context("fork").Pool(workers, initializer=sc.replay.init) as pool:
        ref = original(pool, ids, p)
        fast = pool.map(sc.work, zip(ids, p), chunksize=2)
    parity = compare(ref, tuple(np.stack(v) for v in list(zip(*fast))[:3]))
    out = dict(
        epoch=epoch,
        keys=KEYS,
        names=NAMES,
        frames=len(ids),
        logs=len(np.unique(g)),
        training_prior=dict(
            full=f.tolist(), high=h.tolist(), log_offset=offset.tolist()
        ),
        checkpoint=hashes,
        checks=checks,
        replay=parity,
    )
    s, ok, y = [
        a.reshape(len(ids), len(NAMES), len(KEYS), *a.shape[2:]).swapaxes(0, 1)
        for a in ref
    ]
    assert s.shape == (len(NAMES), len(ids), len(KEYS), 7)
    np.savez(src / "private.npz", ids=ids, z=z, s=s, F=ok, y=y)
    out["summary"] = one.aggregate(s, ok, y, z, NAMES, g)
    out["extra"] = {}
    for main, others in [
        ("IL", ["B", "A", "D0", "D0hr", "D10", "D10hr", "VR", "High"]),
        ("D0freq", ["D0hr"]),
        ("D10freq", ["D10hr"]),
        ("High", ["D0hr", "D10hr"]),
        ("A", ["D0", "D0hr", "D10", "D10hr"]),
    ]:
        names = [main] + others
        sel = [NAMES.index(k) for k in names]
        q = one.aggregate(s[sel], ok[sel], y[sel], z[sel], names, g)["models"]
        out["extra"][main] = {
            k: {
                label: v
                for label, v in q[k].items()
                if label in ("vs_first", "lost_F", "gained_F", "switch")
            }
            for k in others
        }
    keys = {}
    for j, key in enumerate(KEYS):
        d = one.aggregate(
            s[:, :, j : j + 1], ok[:, :, j : j + 1], y[:, :, j : j + 1], z, NAMES, g
        )["models"]
        keys[str(key)] = {k: v["level"] for k, v in d.items()}
    write(src / "by-key.json", keys)
    write(src / "panel.json", out)
    print("done", epoch, parity)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("work", type=Path)
    ap.add_argument("epoch", type=int)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    score(a.work, a.epoch, a.workers)
