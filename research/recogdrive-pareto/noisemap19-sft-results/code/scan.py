"""Re-evaluate finite-bank class information on the full official training split."""
import numpy as np, sys, os, json, time
from pathlib import Path
import multiprocessing as mp

sys.path.insert(0, os.environ["S"])
from condition_gap import condition_gap
from bank_scan import norm_odo, alpha_schedule

root = Path(os.environ["P1"])
nav = Path(os.environ["NAV8"])
design = root / "design"


def read(k, d=design):
    return np.load(d / (k + ".npy"), mmap_mode="r")


AB = read("active", root)
assert np.array_equal(AB, alpha_schedule())
group = read("group")
split = read("split")
plan = read("plan", nav)
offs = read("offset", nav)
label = read("label")


def prefix(seed, fold, n):
    rng = np.random.default_rng(seed)
    pool = {
        g: list(rng.permutation(np.flatnonzero((split == fold) & (group == g))))
        for g in np.unique(group[split == fold])
    }
    ids = []
    while len(ids) < n:
        for k in rng.permutation(list(pool)):
            ids.append(pool[k].pop())
            if not pool[k]:
                del pool[k]
            if len(ids) == n:
                break
    return np.array(ids)


def calc(arg):
    i, draws, seed = arg
    a, b = offs[i : i + 2]
    y = label[a:b]
    if len(np.unique(y)) < 2:
        return None
    return [
        r["G"]
        for r in condition_gap(
            norm_odo(plan[a:b]), y, AB, draws=draws, batch=128, seed=seed + int(i)
        )["steps"]
    ]


def run(n, draws, seed, pool):
    ids = prefix(seed, 0, n)
    assert (split[ids] == 0).all()
    data = pool.map(calc, [(i, draws, seed) for i in ids], chunksize=2)
    logs = group[[i for i, r in zip(ids, data) if r is not None]]
    m = np.array([r for r in data if r is not None])
    log = np.stack([m[logs == k].mean(0) for k in np.unique(logs)])
    mean = log.mean(0)
    summary = dict(
        n=n,
        draws=draws,
        seed=seed,
        multi=len(m),
        logs=len(log),
        peak_t=int(mean.argmax()),
        G_log_equal=mean.tolist(),
        classes=read("support")[ids].sum(0).tolist(),
        per_scene_peak=np.bincount(m.argmax(1), minlength=100).tolist(),
    )
    print(n, len(m), summary["peak_t"], mean.max(), flush=True)
    (root / f"official{n}.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    with mp.get_context("fork").Pool(24) as pool:
        run(256, 128, 1957, pool)
        run(2048, 512, 1987, pool)
