"""Single-node inference driver. Identity keyed shards, bounded asynchronous scoring."""

from data19 import *
import sys, multiprocessing as mp, concurrent.futures as cf, contextlib

sys.path.insert(0, str(kit.parent / "code/noisemap19"))
import run
from run import k, torch, replay, Graph, random, gen, patch
from sampler_factorial import generate, ARMS

rank = int(os.environ.get("LOCAL_RANK", "0"))
world = int(os.environ.get("WORLD_SIZE", "1"))
dev = "cuda:" + str(rank)


def load():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_device(rank)
    m = k.create("public", dev).eval().requires_grad_(False)
    assert m.config.sampling_method == "ddim" and m.ddim_t.tolist() == [
        80,
        60,
        40,
        20,
        0,
    ]
    Graph.mod = m.model
    return m


def batches(m, rr, seq, io):
    fetch = lambda ids: k.batch([rr[i] for i in ids], "cpu")
    jobs = [io.submit(fetch, ids) for ids in seq[:4]]
    for j, ids in enumerate(seq):
        h, a, t = jobs.pop(0).result()
        if j + 4 < len(seq):
            jobs.append(io.submit(fetch, seq[j + 4]))
        pair = [rr[i] for i in ids]
        assert t == [r["token"] for r in pair]
        state = k.BatchFeature(
            data=dict(
                his_traj=a.his_traj.to(dev), status_feature=a.status_feature.to(dev)
            )
        )
        h = h.to(dev)
        yield ids, pair, h, state, k.context(m, h, state)


def chunks(idx):
    return [
        idx[j : j + 2] if j + 1 < len(idx) else [idx[j]] * 2
        for j in range(0, len(idx), 2)
    ]


def save(path, a):
    tmp = path.with_suffix(".tmp" + str(os.getpid()))
    with tmp.open("xb") as f:
        np.savez(f, **a)
    tmp.replace(path)


def score(r, p):
    assert p.ndim == 3 and p.shape[1:] == (8, 3) and np.isfinite(p).all()
    a = replay.run(r, p)
    if not a["fast"]:
        assert np.isfinite(a["score"]).all()
    return a


def driver(cls, out, extra=False, limit=None, selection=None, options=None):
    st = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{rank:02d}.npz"
    rr = rows(extra)
    data = cache(extra)
    ix = list(range(len(rr))) if selection is None else list(selection)
    seq = ix[:limit][rank::world]
    if not seq:
        return
    if path.exists():
        with np.load(path) as x:
            assert x["idx"].tolist() == [rr[i]["idx"] for i in seq]
        return
    todo = []
    done = []
    wait = 0

    def pop():
        nonlocal wait
        x, f = todo.pop(0)
        t = time.monotonic()
        x.update(f.result(timeout=600))
        wait += time.monotonic() - t
        done.append(x)

    with (
        cf.ProcessPoolExecutor(
            4, mp_context=mp.get_context("fork"), initializer=replay.init
        ) as pool,
        cf.ThreadPoolExecutor(2) as io,
    ):
        pool.submit(os.getpid).result()
        m = load()
        op = cls(m, data, out, options)
        with torch.no_grad(), k.simple(m):
            for j, (ids, pair, h, state, ctx) in enumerate(
                batches(m, rr, chunks(seq), io)
            ):
                result = op(ids, pair, h, state, ctx, j == 0)
                for b, i in enumerate(ids):
                    if b and i == ids[0]:
                        continue
                    r = rr[i]
                    rec = {key: v[b] for key, v in result.items()}
                    rec.update(idx=r["idx"], token=r["token"])
                    todo.append((rec, pool.submit(score, r, rec["p"])))
                while len(todo) > 4:
                    pop()
                if j == 0:
                    while todo:
                        pop()
                    if hasattr(op, "verify"):
                        op.verify(done, ids)
        while todo:
            pop()
    a = {key: np.stack([x[key] for x in done]) for key in done[0]}
    assert a["idx"].tolist() == [rr[i]["idx"] for i in seq]
    save(path, a)
    put(
        out / f"cost{rank:02d}.json",
        dict(
            frames=len(seq),
            plans=len(seq) * a["p"].shape[1],
            seconds=time.monotonic() - st,
            wait=wait,
            checked=a["checked"].sum(),
            slow=(1 - a["fast"]).sum(),
            max_error=a["scalar_error"].max(),
            mib=torch.cuda.max_memory_allocated() / 2**20,
        ),
    )
    print("saved", out.name, rank, len(seq), time.monotonic() - st, flush=True)
