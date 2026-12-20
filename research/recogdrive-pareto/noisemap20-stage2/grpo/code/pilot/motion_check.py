"""Replay first 16 plans using the full simulator and extract continuous motion attributes."""

from pathlib import Path
import argparse
import multiprocessing as mp
import lzma
import numpy as np
from score_curve import _relative, _passed, replay, rows, classify
from analyze_pools import P1


def one(item):
    i, p = item
    raw = lzma.decompress(replay.retry(lambda: replay.metric(rows[i]).read_bytes()))
    s, w, c = replay.sim(raw, p, False)
    b = c.ego_state.rear_axle
    x = _relative(w, [b.x, b.y, b.heading])
    return s, _passed(s), classify(x), x


def replay_specs(root, specs, workers):
    path = root / "motion"
    path.mkdir(exist_ok=True)
    with mp.get_context("fork").Pool(workers, initializer=replay.init) as pool:
        for spec in specs:
            origin = (
                (P1 / "curves/50/D0-19") if spec == "D0-0" else (root / "pools" / spec)
            )
            dest = path / (spec + ".npz")
            if dest.exists():
                continue
            with np.load(origin / "private.npz") as data:
                ids = data["row"]
                ix = np.flatnonzero(data["fold"] == 2)
                assert len(ix) == 320
                idx = ix[np.argsort(ids[ix])]
                frames = ids[idx]
                parts = []
                for j in range(16):
                    with np.load(origin / f"{j}.npz") as a:
                        parts.append((a["row"], a["p"][:, :16]))
                np.testing.assert_array_equal(
                    ids, np.concatenate([v for v, p in parts])
                )
                plans = np.concatenate([p for v, p in parts])[idx]
                items = pool.map(one, zip(frames, plans), chunksize=1)
                s, f, y, x = map(np.stack, zip(*items))
                np.testing.assert_array_equal(f, data["F"][idx, :16])
                np.testing.assert_array_equal(y, data["y"][idx, :16])
                err = np.abs(s - data["score"][idx, :16]).max()
                assert err < 1.0e-5, err
                assert np.isfinite(x).all()
                with dest.with_suffix(".tmp").open("wb") as h:
                    np.savez(
                        h,
                        ids=frames,
                        turn=data["turn"][idx],
                        s=s,
                        f=f,
                        y=y,
                        x=x,
                        err=err,
                    )
                dest.with_suffix(".tmp").replace(dest)
                print(spec, len(items), err, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("specs", nargs="+")
    p.add_argument("--workers", type=int, default=14)
    opt = p.parse_args()
    replay_specs(opt.root, opt.specs, opt.workers)
