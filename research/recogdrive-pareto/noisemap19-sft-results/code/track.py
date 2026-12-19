"""Derive the Stage 2 execution targets for both GT and the sealed full bank."""
import numpy as np
import time, sys, os, json, pickle, lzma, multiprocessing as mp
from pathlib import Path

P = Path(os.environ["P"])
sys.path[:0] = [
    str(P / d)
    for d in ["noisemap19-intent-learning", "code/noisemap19", "code/b14", "code"]
]
from maneuvers import classify
from cache8 import _relative
import tracking19 as tr
from core import metric, retry
from navsim.evaluate.pdm_score_batch import (
    _trajectory_arrays_to_state_array_interpolated_exact as fast,
    get_trajectory_as_array,
    transform_trajectory,
    Trajectory,
)

nav = Path(os.environ["NAV8"])
rows = json.loads((Path(os.environ["BANK_ROOT"]) / "meta/train103.json").read_bytes())
out = Path(os.environ["P1"]) / "tracking"
out.mkdir(exist_ok=True)
tokens = np.load(nav / "tokens.npy")
assert np.array_equal(tokens, [r["token"] for r in rows])
offset = np.load(nav / "offset.npy")
plans = np.load(nav / "plan.npy", mmap_mode="r")


def one(j):
    target = out / f"{j}.npz"
    if target.exists():
        return j
    i0 = j * 128
    labels = []
    checks = 0
    for i in range(i0, min(len(rows), i0 + 128)):
        row = rows[i]
        cache = pickle.loads(lzma.decompress(retry(lambda: metric(row).read_bytes())))
        a, b = offset[i : i + 2]
        p = np.concatenate([np.asarray(row["gt"], np.float32)[None], plans[a:b]])
        ego = cache.ego_state
        origin = ego.rear_axle
        pdm = get_trajectory_as_array(cache.trajectory, tr.sampling, ego.time_point)
        states = fast(cache, p.astype(float), tr.sampling)

        def tracks(states):
            x = tr.sim.simulate_proposals(np.concatenate([pdm[None], states]), ego)[
                1:, 5::5, :3
            ]
            return _relative(x, [origin.x, origin.y, origin.heading])

        x = tracks(states)
        if i % 128 == 0:
            sample = p[:3]
            plain = np.stack(
                [
                    get_trajectory_as_array(
                        transform_trajectory(Trajectory(q), ego),
                        tr.sampling,
                        ego.time_point,
                    )
                    for q in sample
                ]
            )
            other = tracks(plain)
            np.testing.assert_allclose(x[: len(sample)], other, atol=1e-5, rtol=1e-6)
            np.testing.assert_array_equal(classify(other), classify(x[: len(sample)]))
            checks += len(sample)
        labels.append(classify(x).astype("int8"))
    with target.with_suffix(".tmp").open("wb") as f:
        np.savez(
            f,
            gt=np.array([v[0] for v in labels]),
            execution=np.concatenate([v[1:] for v in labels]),
            checks=checks,
        )
    target.with_suffix(".tmp").replace(target)
    return j


if __name__ == "__main__":
    start = time.time()
    n = (len(rows) + 127) // 128
    with mp.get_context("fork").Pool(
        int(os.environ.get("NPROC", "68")), initializer=tr.init
    ) as pool:
        for t, j in enumerate(pool.imap_unordered(one, range(n)), 1):
            if t % 20 == 0 or t < 4:
                print(t, n, round(time.time() - start, 2), flush=True)
    m = [dict(np.load(out / f"{j}.npz")) for j in range(n)]
    data = {k: np.concatenate([q[k] for q in m]) for k in ["gt", "execution"]}
    assert len(data["gt"]) == len(rows) and len(data["execution"]) == len(plans)
    for k, v in data.items():
        print(k, np.bincount(v).tolist())
    print("paired", sum(int(q["checks"]) for q in m))
    np.savez(out.parent / "tracked.tmp.npz", **data)
    (out.parent / "tracked.tmp.npz").replace(out.parent / "tracked.npz")
