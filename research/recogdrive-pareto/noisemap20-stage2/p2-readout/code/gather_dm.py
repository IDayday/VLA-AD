"""Recover each arm's own feedback, including failures and repeats."""

import argparse
import hashlib
import json
import time
import os
from pathlib import Path
import numpy as np
from route import ARMS, SEEDS, batches
from fit_value import get, ROOT, DESIGN


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def save(path, **kw):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **kw)
    tmp.replace(path)


def record(path, d):
    path.write_text(json.dumps(d, allow_nan=False, indent=2) + "\n")


def read(path):
    return json.loads(path.read_bytes())


def features(out):
    base = ROOT / "route-value/100/full"
    ids, train, h = get(base, "train")
    old, held, old_h = get(base, "held")
    assert old_h == h and len(ids) == 8192 and len(old) == 512
    with np.load(ROOT / "bridge/100/D0/scored.npz") as a:
        b = a["fold"] == 2
        old_ids = a["idx"][b]
        idx = np.searchsorted(old, old_ids)
        np.testing.assert_array_equal(old[idx], old_ids)
        x1 = held.numpy()[idx]
        np.testing.assert_allclose(x1[:, -8:], a["pi"][b], atol=2e-6, rtol=0)
    report = read(out / "observations.json")
    proof = read(Path(os.environ["QROOT"]) / "matched/100/verified.json")["full"]
    assert (
        proof["step"] == 66500
        and proof["tensors"] == 562
        and proof["frozen"] == h
        and proof["full"]
    )
    report["identity"] = proof
    assert sha(out / "observations.npz") == report["sha"] and report["checkpoint"] == h
    with np.load(out / "observations.npz") as a:
        assert a["sha"].item() == h
        x2 = a["x"]
        ids2 = a["row"]
    tests = np.r_[old_ids, ids2]
    assert len(tests) == len(set(tests)) == 876 and len(ids2) == 620
    selected = np.random.default_rng(271828).choice(
        np.setdiff1d(
            np.arange(len(ids)),
            np.random.default_rng(230719).choice(8192, 570, replace=False),
        ),
        2048,
        replace=False,
    )
    g = np.load(DESIGN / "group.npy")
    split = np.load(DESIGN / "split.npy")
    assert (split[ids] == 0).all() and (split[tests] == 1).all()
    assert not set(g[ids]) & set(g[tests]) and not set(g[old_ids]) & set(g[ids2])
    train_groups = np.unique(g[ids])
    val_logs = np.random.default_rng(416020).permutation(train_groups)[
        : round(len(train_groups) * 0.2)
    ]
    y = ids[selected]
    x = train.numpy()[selected]
    valid = np.isin(g[y], val_logs)
    assert valid.sum() > 100 and not set(g[y[valid]]) & set(g[y[~valid]])
    test = np.concatenate((x1, x2))
    assert (
        x.shape == (2048, 1760)
        and test.shape == (876, 1760)
        and np.isfinite(test).all()
    )
    save(out / "context.npz", x=x, ids=y, valid=valid, test=test, tests=tests)
    report.update(
        inputs=digest(y),
        prior=digest(x[:, -8:].astype(float)),
        train=int((~valid).sum()),
        valid=int(valid.sum()),
        context=sha(out / "context.npz"),
        groups=[len(set(g[z])) for z in (y[~valid], y[valid], old_ids, ids2)],
    )
    record(out / "context.json", report)
    return report


def feedback(out, m, seed, feat):
    start = time.monotonic()
    src = ROOT / "route-repeat/relative" / m / str(seed)
    cfg = read(src / "config.json")
    assert cfg["arms"] == list(ARMS) and cfg["seed"] == seed and cfg["name"] == m
    assert cfg["ids"] == feat["inputs"] and cfg["observations"] == feat["prior"]
    seq = batches(seed, 2048)
    assert digest(seq) == cfg["schedule"]
    assert (
        cfg["epoch"] == 100
        and cfg["baseline"] == "group"
        and cfg["sample_offset"] == 2000006
    )
    if m == "D0":
        assert cfg["generator"] == feat["identity"]["archive"]
    assert (
        cfg["generator"]
        == read(ROOT / "sota" / (m + "-19") / "epoch100-step66500-full.json")["sha256"]
    )
    count = np.zeros((4, 2048, 8), dtype=np.int64)
    sums = np.zeros((*count.shape, 3), dtype=float)
    source = []
    for hi in range(25, 1601, 25):
        f = src / f"step-{hi:04}.npz"
        info = read(f.with_suffix(".json"))
        source.append(sha(f))
        assert source[-1] == info["sha"]
        with np.load(f) as a:
            idx = a["idx"]
            z = a["z"]
            table = a["table"]
            np.testing.assert_array_equal(idx, seq[hi - 25 : hi])
            np.testing.assert_array_equal(a["step"], np.arange(hi - 24, hi + 1))
        assert z.shape == (25, 4, 16, 16) and table.shape == (*z.shape, 9)
        assert np.isfinite(table).all() and (z >= 0).all() and (z < 8).all()
        f = table[..., 7]
        np.testing.assert_array_equal(
            f, (table[..., [1, 2, 4, 5, 6]] >= 0.999999).all(-1)
        )
        y = np.stack((table[..., 0] * f, f, table[..., 3]), -1)
        bins = (np.arange(4)[None, :, None, None], idx[:, None, :, None], z)
        np.add.at(count, bins, 1)
        np.add.at(sums, bins, y)
    exposures = np.bincount(seq.ravel(), minlength=2048)
    np.testing.assert_array_equal(count.sum(-1), np.tile(16 * exposures, (4, 1)))
    np.testing.assert_array_equal(count[3], np.tile(2 * exposures[:, None], (1, 8)))
    means = sums / np.maximum(count[..., None], 1)
    assert np.all((means >= 0) & (means <= 1.000001))
    p = out / f"{m}-{seed}.npz"
    save(p, means=means, count=count)
    detail = dict(
        model=m,
        seed=seed,
        generator=cfg["generator"],
        schedule=cfg["schedule"],
        source_sha=hashlib.sha256("".join(source).encode()).hexdigest(),
        combined=sha(p),
        arms=ARMS,
        feedback=count.sum((1, 2)).tolist(),
        frames=int((exposures > 0).sum()),
        classes=(count > 0).sum(2).mean(1).tolist(),
        seconds=time.monotonic() - start,
    )
    record(p.with_suffix(".json"), detail)
    print(
        m,
        seed,
        detail["frames"],
        np.round(detail["classes"], 3),
        round(detail["seconds"], 1),
        flush=True,
    )


def main(out):
    feat = features(out)
    print(
        "fit and validation", feat["train"], feat["valid"], feat["groups"], flush=True
    )
    for seed in SEEDS:
        for m in ("D0", "neg"):
            feedback(out, m, seed, feat)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    main(**vars(p.parse_args()))
