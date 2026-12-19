"""Private V1 outcomes for each query, without simulated score inputs at deployment."""
import argparse, multiprocessing as mp, time, lzma, os, sys, json
from pathlib import Path
import numpy as np
from score_curve import replay, rows, _passed, _relative, classify, root, group


def execute(task):
    i, plans = task
    buf = lzma.decompress(replay.retry(lambda: replay.metric(rows[i]).read_bytes()))
    m, w, c = replay.sim(buf, plans, False)
    origin = c.ego_state.rear_axle
    labels = classify(_relative(w, [origin.x, origin.y, origin.heading]))
    assert m.shape == (len(plans), 7) and np.isfinite(m).all()
    return np.column_stack([m, _passed(m), labels])


def main(args):
    start = time.monotonic()
    dest = args.out
    if args.solo:
        files = sorted(dest.glob("solo-*.npz"))
        target = dest / "single.npz"
    else:
        files = sorted(dest.glob("train-*.npz"))
        target = dest / "labels.npz"
    assert len(files) == args.ranks and not target.exists()
    allrows = []
    p = []
    digests = set()
    for f in files:
        with np.load(f, allow_pickle=False) as d:
            allrows.append(d["row"])
            digests.add(d["sha"].item())
            p.append(d["plans"])
    assert len(digests) == 1
    ids = np.concatenate(allrows)
    plans = np.concatenate(p)
    assert len(np.unique(ids)) == len(ids) and len(ids) == len(plans)
    split = np.load(root / "design/split.npy")
    assert np.all(split[ids] == int(args.solo))
    if not args.solo:
        chosen = np.random.default_rng(416019).choice(
            np.flatnonzero(split == 0), 8192, replace=False
        )
        if args.test:
            chosen = chosen[:16]
        assert np.array_equal(np.sort(ids), np.sort(chosen)) and plans.shape[1:] == (
            25,
            8,
            3,
        )
    else:
        assert len(ids) == 320 and plans.shape[1:] == (2, 8, 3)
    with mp.get_context("fork").Pool(args.workers, initializer=replay.init) as pool:
        results = []
        for j, a in enumerate(pool.imap(execute, zip(ids, plans), chunksize=4)):
            results.append(a)
            if (j + 1) % 1024 == 0:
                print("scored", j + 1, round(time.monotonic() - start, 2), flush=True)
    score = np.stack(results)
    np.testing.assert_allclose(
        score[..., 0],
        score[..., 1]
        * score[..., 2]
        * (score[..., 3] * 5 + score[..., 4] * 5 + score[..., 5] * 2)
        / 12,
        atol=1.0e-6,
    )
    tmp = target.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, row=ids, score=score, sha=next(iter(digests)))
    tmp.replace(target)
    print(
        "verified",
        score.shape,
        len(np.unique(group[ids])),
        round(time.monotonic() - start, 2),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--ranks", type=int, default=16)
    p.add_argument("--workers", type=int, default=36)
    p.add_argument("--solo", action="store_true")
    p.add_argument("--test", action="store_true")
    main(p.parse_args())
