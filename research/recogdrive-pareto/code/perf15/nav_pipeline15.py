"""Preserve single-scene S0 inference. Send finished predictions to CPU workers for independent scalar scoring."""

from reuse15 import V, Pipeline, clock, mp, ProcessPoolExecutor
from paired import *
import lzma, pickle
from collections import deque


def score_pair(row, p, q, index):
    assert not torch.cuda.is_initialized()
    path = (
        t.METRICS.parent
        / "metric_cache"
        / row["log"]
        / "unknown"
        / row["token"]
        / "metric_cache.pkl"
    )
    cache = c.retry(lambda: pickle.loads(lzma.decompress(path.read_bytes())))
    step = t.TrajectorySampling(num_poses=40, interval_length=0.1)
    sim = t.PDMSimulator(step)
    scorer = t.PDMScorer(step)
    rec = dict(token=row["token"], log=row["log"], seed=row["seed"], index=index)
    for name, arr in [("base", p), ("full", q)]:
        assert arr.shape == (8, 3) and np.isfinite(arr).all()
        if name == "full" and not index:
            assert np.array_equal(p, q)
            rec[name] = rec["base"]
        else:
            metrics = t.asdict(
                t.pdm_score(copy.deepcopy(cache), t.Trajectory(arr), step, sim, scorer)
            )
            rec[name] = [float(metrics[k]) for k in keys]
        rec[name + "_trajectory"] = arr.tolist()
    return rec


@torch.no_grad()
def stream_eval(m, head, dev, rank, slot, pipe, limit=None):
    m.eval()
    head.eval()
    refs = load(R / "meta/test_s0.json")[rank::16][:limit]
    results = []
    jobs = deque()
    # The existing training process scores half the eval scenes. The second is temporary.
    start = clock()
    with ProcessPoolExecutor(
        max_workers=1, mp_context=mp.get_context("spawn")
    ) as extra:
        pending = {
            i: pipe.io.submit(t.load_features, row) for i, row in enumerate(refs[:4])
        }
        for i, row in enumerate(refs):
            h, hist, st = pending.pop(i).result()
            if i + 4 < len(refs):
                pending[i + 4] = pipe.io.submit(t.load_features, refs[i + 4])
            a = BatchFeature(
                data=dict(
                    his_traj=hist.reshape(1, 12).float().to(dev),
                    status_feature=st.reshape(1, 8).float().to(dev),
                )
            )
            torch.manual_seed(row["seed"])
            p, z = native(m, h.unsqueeze(0).to(dev), a)
            q, k = head.correct(p, a, z)
            pair = torch.cat((p, q)).detach().cpu().numpy()
            pool = extra if i % 2 else pipe.score
            jobs.append(pool.submit(score_pair, row, pair[0], pair[1], int(k.item())))
            if len(jobs) >= 32:
                results.append(jobs.popleft().result(timeout=180))
            if not rank and i % 100 == 0:
                print(
                    "paired navtest",
                    slot.name,
                    i,
                    len(refs),
                    "scored",
                    len(results),
                    round(clock() - start, 1),
                    flush=True,
                )
        while jobs:
            results.append(jobs.popleft().result(timeout=180))
    assert [r["token"] for r in results] == [r["token"] for r in refs]
    for key in ("base", "full"):
        validate(np.asarray([r[key] for r in results]))
    c.retry(lambda: c.write(slot / f"scores-{rank:02d}.json", results))
    m.train()
    setup(m)
    head.train()
    return results
