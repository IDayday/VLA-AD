"""World-frame PDM replay of the shared-noise and prefix pools. Writes no identities to reports."""
import numpy as np, sys, os, json, lzma, multiprocessing as mp, time
from pathlib import Path

P = Path(os.environ["P"])
sys.path[:0] = [os.environ["S"]] + [
    str(P / d)
    for d in ["noisemap19-intent-learning", "code/noisemap19", "code/b14", "code"]
]
import replay
from cache8 import _relative, _passed
from maneuvers import classify
from paired_control import report

root = Path(os.environ["P1"])
rows = json.loads((Path(os.environ["BANK_ROOT"]) / "meta/train103.json").read_text())
support = np.load(root / "design/support.npy")
group = np.load(root / "design/group.npy")


def work(item):
    i, p = item
    r = rows[i]
    raw = lzma.decompress(replay.retry(lambda: replay.metric(r).read_bytes()))
    m, w, c = replay.sim(raw, p, True)
    if i % 31 == 0:
        ref, track, _ = replay.sim(raw, p[:4], False)
        np.testing.assert_allclose(ref, m[:4], atol=1.0e-5, rtol=1.0e-6)
        np.testing.assert_allclose(track, w[:4], atol=1.0e-5, rtol=1.0e-6)
    assert np.isfinite(m).all()
    b = c.ego_state.rear_axle
    x = _relative(w, [b.x, b.y, b.heading])
    return m, _passed(m), classify(x), classify(p), x[:, -1, 0]


def mean(v, g):
    return float(np.mean([np.mean(v[g == j]) for j in np.unique(g)]))


def analyze(d, pool):
    start = time.time()
    shards = [dict(np.load(d / f"{i}.npz")) for i in range(16)]
    n = int(shards[0]["limit"])
    data = {
        k: np.concatenate([x[k] for x in shards])
        for k in ("row", "fold", "turn", "p", "pi")
    }
    ids = data["row"]
    assert len(ids) == len(set(ids)) and np.all(
        np.load(root / "design/split.npy")[ids] == 1
    )
    file = d / "private.npz"
    if not file.exists():
        result = pool.map(work, zip(ids, data.pop("p")), chunksize=2)
        data.update(
            dict(zip(["score", "F", "y", "plan", "dist"], map(np.stack, zip(*result))))
        )
        with file.with_suffix(".tmp").open("wb") as f:
            np.savez_compressed(f, **data)
        file.with_suffix(".tmp").replace(file)
    data = dict(np.load(file))
    summary = {}
    for fold in (1, 2):
        for turn in (0, 1):
            mask = (data["fold"] == fold) & (data["turn"] == turn)
            if not mask.any():
                continue
            sel = ids[mask]
            g = group[sel]
            sup = support[sel]
            y, ok, score, plan = (data[k][mask] for k in ("y", "F", "score", "plan"))
            end = 8 * fold
            control = report(
                y[:, :end].reshape(-1, fold, 8),
                ok[:, :end].reshape(-1, fold, 8),
                sup,
                g,
            )
            confusion = np.zeros((8, 8), int)
            np.add.at(
                confusion,
                (np.tile(np.arange(8), len(sel) * fold), y[:, :end].ravel()),
                1,
            )
            solo = dict(
                F=mean(ok[:, 16], g),
                PDMS=mean(score[:, 16, 0], g),
                NC=mean(score[:, 16, 1], g),
                progress=mean(score[:, 16, 3], g),
            )
            coverage = {}
            for j in range((y.shape[1] - 17) // max(1, n)):
                for k in (1, 2, 4, 8, 16, 32, 64):
                    if k > n:
                        break
                    sl = slice(17 + j * n, 17 + j * n + k)
                    found = (np.eye(8, dtype=bool)[y[:, sl]] & ok[:, sl, None]).any(1)
                    best = np.where(ok[:, sl], score[:, sl, 0], 0).max(1)
                    coverage[f"{j}-{k}"] = dict(
                        classes=mean(found.sum(1), g),
                        witness=mean((found & sup).sum(1) / sup.sum(1), g),
                        outside=mean((found & ~sup).sum(1), g),
                        best=mean(best, g),
                        F=mean(ok[:, sl], g),
                        PDMS=mean(score[:, sl, 0], g),
                    )
            summary[f"{fold}-{turn}"] = dict(
                control=control,
                solo=solo,
                coverage=coverage,
                confusion=confusion.tolist(),
                plan_exec_change=mean((plan[:, :end] != y[:, :end]), g),
            )
    (d / "report.json").write_text(json.dumps(summary, allow_nan=False, indent=2))
    print(d.name, len(ids), time.time() - start, flush=True)


if __name__ == "__main__":
    with mp.get_context("fork").Pool(
        int(os.environ.get("WORKERS", "16")), initializer=replay.init
    ) as pool:
        for path in sys.argv[1:]:
            analyze(Path(path), pool)
