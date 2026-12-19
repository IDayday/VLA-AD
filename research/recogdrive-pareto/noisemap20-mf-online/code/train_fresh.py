"""Train four observation-only routers on fresh proposals with identical update budgets."""
import numpy as np
import torch
import os, sys, time, json, hashlib, fcntl, argparse
from pathlib import Path
from frozen import load_model, load, generate, digest, root
from route import (
    batches,
    draw,
    update,
    prepare,
    SEEDS,
    ARMS,
    CHECKS,
    N,
    K,
    A,
    LR,
    BASE,
    selftest,
)
from service import Replay


def emit(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, allow_nan=False, indent=2) + "\n")
    temp.replace(path)


def store(path, records):
    # Completed step blocks are immutable. Avoid a partial tail on restart.
    assert not path.exists()
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez(f, **{k: np.stack([r[k] for r in records]) for k in records[0]})
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)
    return digest(path)


def batch(ctx, ix):
    j = torch.as_tensor(ix, dtype=torch.long, device="cuda")
    return {k: v.index_select(0, j) for k, v in ctx.items()}


def concat(a):
    return a.swapaxes(0, 1).reshape(len(a[0]), -1, *a.shape[3:])


def undo(p):
    return p.reshape(len(p), A, K, *p.shape[2:]).swapaxes(0, 1)


def setup(dest, info):
    path = dest / "config.json"
    if path.exists():
        assert json.loads(path.read_text()) == info
    else:
        emit(path, info)


def audit_generation(model, c, z, eps, pred):
    reduced = generate(model, c, z[:, :1], eps[:, :1])
    single = generate(model, {k: v[:1] for k, v in c.items()}, z[:1, :1], eps[:1, :1])
    subset = generate(model, c, z[:, :K], eps[:, :K])
    errors = []
    for y in (reduced, single, subset):
        ref = pred[: len(y), : y.shape[1]]
        np.testing.assert_allclose(ref, y, rtol=1.0e-4, atol=1.0e-3)
        errors.append(float(np.abs(y - ref).max()))
    return errors


def train(root_dir, seed, steps, model, ctx, replay, block=25):
    fold = root_dir / str(seed)
    fold.mkdir(exist_ok=True, parents=True)
    x, b = prepare(ctx)
    assert len(x) == 570
    frames = batches(seed)
    w = np.zeros((A, 17, 8))
    records = []
    wall = time.monotonic()
    history = []
    for first in range(1, steps + 1, block):
        last = min(first + block - 1, steps)
        file = fold / f"b{first:04d}-{last:04d}.npz"
        meta = file.with_suffix(".json")
        if file.exists() and meta.exists():
            prev = json.loads(meta.read_text())
            assert prev["file"] == digest(file)
            with np.load(file) as r:
                assert np.array_equal(w, r["before"][0]) and np.array_equal(
                    frames[first - 1 : last], r["idx"]
                )
                w = r["after"][-1]
            history.append(prev)
            continue
        if file.exists():
            raise RuntimeError("Check incomplete archive before resuming")
        records = []
        t0 = time.monotonic()
        extra = []
        for j in range(first, last + 1):
            ix = frames[j - 1]
            d = draw(w, x[ix], b[ix], seed, j)
            c = batch(ctx, ix)
            z = concat(d["z"])
            eps = concat(d["eps"])
            start = time.monotonic()
            p = generate(model, c, z, eps)
            generated = time.monotonic()
            assert p.shape == (N, K * A, 8, 3) and np.isfinite(p).all()
            if j == 1 or j in CHECKS:
                extra.append([j, *audit_generation(model, c, z, eps, p)])
            t = time.monotonic()
            scored, tests = replay(ix, p)
            end = time.monotonic()
            m = undo(scored)
            grad, after = update(x[ix], b[ix], w, d, m)
            assert m.shape == (A, N, K, 9) and np.isfinite(grad).all()
            records.append(
                dict(
                    **d,
                    step=j,
                    idx=ix,
                    plan=undo(p),
                    before=w,
                    grad=grad,
                    after=after,
                    score=m,
                    check=tests,
                    seconds=[generated - start, end - t],
                )
            )
            w = after
            if j <= 2 or j % 25 == 0 or j == steps:
                print(
                    seed,
                    j,
                    round(end - wall, 2),
                    "times",
                    round(generated - start, 3),
                    round(end - t, 3),
                    "R",
                    np.round((m[..., 0] * m[..., 7]).mean((1, 2)), 4),
                    flush=True,
                )
        spec = dict(
            seed=seed,
            first=first,
            last=last,
            seconds=time.monotonic() - t0,
            file=store(file, records),
            generator_replay=extra,
        )
        emit(meta, spec)
        history.append(spec)
        emit(
            fold / "state.json",
            dict(
                step=last,
                blocks=len(history),
                seconds=sum(y["seconds"] for y in history),
                slots=last * A * K * N,
            ),
        )
    assert last == steps
    emit(
        fold / "complete.json",
        dict(step=steps, seed=seed, blocks=history, slots=steps * A * K * N),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=7)
    args = ap.parse_args()
    dest = args.out
    dest.mkdir(exist_ok=True, parents=True)
    lock = (dest / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    torch.manual_seed(8271)
    assert 0 <= args.test < 50
    spec = dict(
        arms=list(ARMS),
        seeds=list(SEEDS) if not args.test else [10007],
        steps=args.test or 1600,
        train=570,
        batch=N,
        group=K,
        rate=LR,
        baseline=BASE,
        checkpoints=list(CHECKS),
        sampler="fresh",
        script={
            f: digest(Path(__file__).with_name(f))
            for f in [
                "train_fresh.py",
                "route.py",
                "service.py",
                "online_score.py",
                "frozen.py",
            ]
        },
        context=digest(root / "train.npz"),
    )
    setup(dest, spec)
    emit(dest / "math.json", selftest())
    with Replay("train", args.workers) as replay:
        model = load_model()
        ctx = load("train")
        emit(dest / "score-meta.json", replay.ready())
        for seed in spec["seeds"]:
            train(
                dest,
                seed,
                spec["steps"],
                model,
                ctx,
                replay,
                block=(2 if args.test else 25),
            )
    print("DONE", spec["seeds"], flush=True)


if __name__ == "__main__":
    main()
