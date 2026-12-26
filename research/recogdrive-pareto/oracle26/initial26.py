"""Read the ego state for rows without a saved rollout. Validate prefix extraction against direct loading."""

from base26 import W, N, SNAP, raw, read, save
import sys, io, time
import numpy as np
import base26 as b
import pickle, lzma, multiprocessing as mp

sys.path.insert(0, str(SNAP / "gridpilot18"))
import replay as rp
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import (
    ego_state_to_state_array as vector,
)
from nuplan.common.actor_state.ego_state import EgoState


def fetch(i, check=False):
    r = b.rows[i]
    t = us[i]
    path = rp.N / "metric_cache_v2" / r["log"] / "unknown" / r["token"] / "metric_cache.pkl"
    with lzma.open(path, "rb") as d:
        header = d.read(145000)
    reader = pickle.Unpickler(io.BytesIO(header))
    try:
        reader.load()
    except (EOFError, pickle.UnpicklingError):
        pass
    states = [
        x
        for x in reader.memo.copy().values()
        if isinstance(x, EgoState) and hasattr(x, "_time_point") and x.time_us == t
    ]
    value = None
    if len(states) >= 2:
        a, c = states[-2:]
        if np.array_equal(vector(a), vector(c)):
            value = vector(c)
    used = value is None
    if used or check:
        cache = pickle.loads(lzma.decompress(raw(path)))
        assert abs(cache.ego_state.time_us - t) == 0
        truth = vector(cache.ego_state)
        if not used:
            assert np.array_equal(value, truth)
        value = truth
    return value, used


def batch(k):
    f = W / "initial" / f"{k:05}.npz"
    if f.exists():
        return
    todo = ids[k : k + 48]
    out = [fetch(i, check=k % 480 == 0 and t == 0) for t, i in enumerate(todo)]
    save(f, idx=todo, z=np.vstack([p for p, _ in out]), fallback=sum(int(u) for _, u in out))


def times():
    tv = np.zeros(N, "i8")
    for q in b.segments:
        tv[q["ids"]] = np.rint(np.array(q["times"]) * 1e6).astype("i8")
    assert tv.min() > 0
    return tv


def required():
    return np.flatnonzero(
        (np.add.reduceat(b.grid_only.astype(int), b.off[:-1]) == 0)
        & (np.maximum.reduceat(read("kind"), b.off[:-1]) < 3)
    )


if __name__ == "__main__":
    b.common()
    us = times()
    ids = required()
    (W / "initial").mkdir(exist_ok=True)
    print("start", len(ids), time.ctime(), flush=True)
    with mp.get_context("fork").Pool(5) as pool:
        for j, _ in enumerate(pool.imap_unordered(batch, range(0, len(ids), 48))):
            if j % 16 == 0:
                print(j, time.ctime(), flush=True)
    print("done", time.ctime())
