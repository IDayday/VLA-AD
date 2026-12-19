"""Train fresh latent policies with an explicit conditional density in the raw Gaussian coordinates."""
from pathlib import Path
import argparse
import fcntl
import json
import time

import numpy as np
import torch
from frozen import load_model, load, generate, digest, root
from route import N, K, A, LR, BASE, ARMS, SEEDS, CHECKS, prepare, batches
from service import Replay
import check_gaussian
import noise_policy as g
import train_fresh as driver


def train(dest, seed, steps, model, ctx, replay, block=25):
    folder = dest / str(seed)
    folder.mkdir(exist_ok=True)
    x, b = prepare(ctx)
    assert len(x) == 570
    ids = batches(seed)
    w, h = g.init()
    begin = time.monotonic()
    history = []
    for first in range(1, steps + 1, block):
        last = min(first + block - 1, steps)
        file = folder / f"b{first:04d}-{last:04d}.npz"
        meta = file.with_suffix(".json")
        if file.exists() or meta.exists():
            note = json.loads(meta.read_text())
            assert note["file"] == digest(file) and note["seed"] == seed
            assert (first, last) == (note["first"], note["last"])
            with np.load(file, allow_pickle=False) as r:
                np.testing.assert_array_equal(ids[first - 1 : last], r["idx"])
                np.testing.assert_array_equal(w, r["before"][0])
                np.testing.assert_array_equal(h, r["before_h"][0])
                np.testing.assert_array_equal(np.arange(first, last + 1), r["step"])
                w, h = r["after"][-1], r["after_h"][-1]
            history.append(note)
            continue
        records = []
        t0 = time.monotonic()
        extra = []
        for j in range(first, last + 1):
            ix = ids[j - 1]
            d = g.draw(w, h, x[ix], b[ix], seed, j)
            c = driver.batch(ctx, ix)
            z = driver.concat(d["z"])
            eps = driver.concat(d["eps"])
            start = time.monotonic()
            p = generate(model, c, z, eps)
            mid = time.monotonic()
            assert p.shape == (N, K * A, 8, 3) and np.isfinite(p).all()
            if j == 1 or j in CHECKS:
                extra.append([j, *driver.audit_generation(model, c, z, eps, p)])
            t = time.monotonic()
            score, checks = replay(ix, p)
            end = time.monotonic()
            m = driver.undo(score)
            assert m.shape == (A, N, K, 9) and np.isfinite(m).all()
            after, after_h, grad, grad_h = g.update(w, h, x[ix], b[ix], d, m)
            assert np.isfinite(after).all() and np.isfinite(after_h).all()
            records.append(
                dict(
                    **d,
                    step=j,
                    idx=ix,
                    plan=driver.undo(p),
                    before=w,
                    grad=grad,
                    after=after,
                    before_h=h,
                    grad_h=grad_h,
                    after_h=after_h,
                    score=m,
                    check=checks,
                    seconds=[mid - start, end - t],
                )
            )
            w, h = after, after_h
            if j <= 2 or j % 25 == 0 or j == steps:
                print(
                    seed,
                    j,
                    round(end - begin, 2),
                    "times",
                    round(mid - start, 3),
                    round(end - t, 3),
                    "R",
                    np.round((m[..., 0] * m[..., 7]).mean((1, 2)), 4),
                    "noise KL",
                    np.round(d["base_kl"][..., 1].mean(1), 6),
                    flush=True,
                )
        info = dict(
            seed=seed,
            first=first,
            last=last,
            seconds=time.monotonic() - t0,
            file=driver.store(file, records),
            generator_replay=extra,
        )
        driver.emit(meta, info)
        history.append(info)
        driver.emit(
            folder / "state.json",
            dict(
                step=last,
                blocks=len(history),
                seconds=sum(y["seconds"] for y in history),
                slots=last * A * K * N,
            ),
        )
    assert last == steps
    driver.emit(
        folder / "complete.json",
        dict(
            step=steps,
            seed=seed,
            blocks=history,
            slots=steps * A * K * N,
        ),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=7)
    args = ap.parse_args()
    assert 0 <= args.test < 50
    dest = args.out
    dest.mkdir(exist_ok=True, parents=True)
    lock = (dest / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    torch.manual_seed(8271)
    folder = Path(driver.__file__).resolve().parent
    scripts = [
        Path(__file__).resolve(),
        Path(g.__file__).resolve(),
        Path(check_gaussian.__file__).resolve(),
    ] + [
        folder / name
        for name in [
            "train_fresh.py",
            "route.py",
            "service.py",
            "online_score.py",
            "frozen.py",
        ]
    ]
    cfg = dict(
        arms=list(ARMS),
        seeds=[10027] if args.test else list(SEEDS),
        steps=args.test or 1600,
        train=570,
        batch=N,
        group=K,
        rate=LR,
        baseline=BASE,
        checkpoints=list(CHECKS),
        sampler="fresh",
        stream=g.STREAM,
        continuous=dict(
            coordinates=g.DM,
            rate=[g.RATE_M, g.RATE_S],
            caps=[g.CAP_M, g.CAP_S],
            scale=g.SQ,
            max_kl=g.MAX_KL,
            baseline="same_request_leave_one_out_else_fixed",
        ),
        script={s.name: digest(s) for s in scripts},
        context=digest(root / "train.npz"),
    )
    ref = json.loads((root / "fixed/config.json").read_text())
    assert all(
        cfg[k] == ref[k]
        for k in [
            "arms",
            "train",
            "batch",
            "group",
            "rate",
            "baseline",
            "checkpoints",
            "sampler",
            "context",
        ]
    )
    assert all(cfg["script"][k] == val for k, val in ref["script"].items())
    if not args.test:
        assert (cfg["seeds"], cfg["steps"]) == (ref["seeds"], ref["steps"])
    driver.setup(dest, cfg)
    driver.emit(dest / "math.json", check_gaussian.test())
    with Replay("train", args.workers) as replay:
        model = load_model()
        ctx = load("train")
        info = replay.ready()
        assert (
            info["sha"]
            == json.loads((root / "fixed/score-meta.json").read_text())["sha"]
        )
        driver.emit(dest / "score-meta.json", info)
        for seed in cfg["seeds"]:
            train(
                dest,
                seed,
                cfg["steps"],
                model,
                ctx,
                replay,
                block=(2 if args.test else 25),
            )
    print("DONE", cfg["seeds"], flush=True)


if __name__ == "__main__":
    main()
