"""V1 replay service. Uses VLA-AD's Python environment, in a separate CPU process."""
import os, sys, hashlib, lzma, pickle, time, json, resource
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import multiprocessing as mp
from multiprocessing.connection import Connection
from unittest.mock import patch
import numpy as np

root = Path(os.environ["P"])
sys.path[:0] = [
    str(root / d)
    for d in (
        "noisemap19-intent-v2",
        "noisemap19-intent-learning",
        "code/noisemap19",
        "code/b14",
        "code",
    )
]
from p2_bank import scenes
from cache8 import _passed, _relative
from maneuvers import classify
import replay
import navsim

assert (
    Path(os.environ["SCORE_VLA"]).resolve() in Path(navsim.__file__).resolve().parents
)
data = []


def preload(fold):
    global data
    rows = scenes(fold, None)
    names = (Path(os.environ["BANK"]) / (fold + ".txt")).read_text().splitlines()
    assert [r["token"] for r in rows] == names

    def get(r):
        compressed = replay.retry(lambda: replay.metric(r).read_bytes())
        return lzma.decompress(compressed)

    with ThreadPoolExecutor(6) as pool:
        data = list(pool.map(get, rows))
    return hashlib.sha256(
        b"".join(hashlib.sha256(a).digest() for a in data)
    ).hexdigest()


def work(item):
    i, p = item
    replay.count += 1
    inspect = replay.count <= 2 or replay.count % 256 == 0
    raw = data[i]
    fallback = False
    if replay.fast:
        try:
            with patch.object(
                replay.PDMDrivableMap, "points_in_polygons", replay.nearby
            ):
                m, x, c = replay.sim(raw, p, True)
            if inspect:
                ref, track, _ = replay.sim(raw, p, False)
                if not (np.array_equal(m, ref) and np.array_equal(x, track)):
                    raise AssertionError("fast path mismatch")
        except Exception as exc:
            print(
                "fall back",
                replay.count,
                type(exc).__name__,
                file=sys.stderr,
                flush=True,
            )
            replay.fast = False
            fallback = True
    if not replay.fast:
        m, x, c = replay.sim(raw, p, False)
    scalar = replay.count == 1
    err = 0.0
    if scalar:
        import tracking19 as tr

        ref = replay.metrics(
            [
                replay.pdm_score(
                    pickle.loads(raw),
                    replay.Trajectory(plan),
                    tr.sampling,
                    tr.sim,
                    tr.scorer,
                )
                for plan in p[:3]
            ]
        )
        np.testing.assert_allclose(m[: len(ref)], ref, atol=1e-5, rtol=1.0e-6)
        err = float(np.abs(m[: len(ref)] - ref).max())
    assert m.shape == (len(p), 7) and np.isfinite(m).all()
    o = c.ego_state.rear_axle
    label = classify(_relative(x, [o.x, o.y, o.heading]))
    return np.column_stack((m, _passed(m), label)), [
        inspect,
        scalar,
        fallback,
        not replay.fast,
        err,
    ]


def serve(fold, fd, n):
    c = Connection(fd)
    start = time.monotonic()
    sha = preload(fold)
    stats = dict(
        sha=sha,
        fold=fold,
        frames=len(data),
        workers=n,
        seconds=time.monotonic() - start,
    )
    with mp.get_context("fork").Pool(n, initializer=replay.init) as pool:
        c.send_bytes(json.dumps(stats).encode())
        while True:
            try:
                r = c.recv_bytes()
            except EOFError:
                return
            if not r:
                return
            ids = np.frombuffer(r, dtype=np.int64)
            assert 0 < len(ids) <= 512 and np.all((0 <= ids) & (ids < len(data)))
            p = np.frombuffer(c.recv_bytes(), dtype=np.float32).reshape(
                len(ids), -1, 8, 3
            )
            assert 1 <= p.shape[1] <= 512 and np.isfinite(p).all()
            result = pool.map(work, zip(ids, p), chunksize=1)
            a, checks = zip(*result)
            c.send_bytes(np.asarray(a, dtype=np.float64, order="C").tobytes())
            c.send_bytes(np.asarray(checks, dtype=np.float64, order="C").tobytes())


if __name__ == "__main__":
    serve(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
