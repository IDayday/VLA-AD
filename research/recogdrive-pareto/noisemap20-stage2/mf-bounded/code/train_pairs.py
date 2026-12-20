"""Reuse the frozen generator, batch schedule, scoring and atomic storage from d20ece9."""
import argparse, fcntl, json
from pathlib import Path
from unittest.mock import patch
import torch
import train_fresh as driver
from frozen import load_model, load, root, digest
from service import Replay
from route import ARMS, SEEDS, CHECKS, N, K, LR
import relative


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--test", type=int, default=0)
    args = ap.parse_args()
    assert 0 <= args.test < 50
    dest = args.out
    dest.mkdir(exist_ok=True, parents=True)
    lock = (dest / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    torch.manual_seed(8271)
    folder = Path(driver.__file__).resolve().parent
    scripts = [Path(__file__).resolve(), Path(relative.__file__).resolve()] + [
        folder / n
        for n in [
            "train_fresh.py",
            "route.py",
            "service.py",
            "online_score.py",
            "frozen.py",
        ]
    ]
    cfg = dict(
        arms=list(ARMS),
        seeds=[10017] if args.test else list(SEEDS),
        steps=args.test or 1600,
        train=570,
        batch=N,
        group=K,
        rate=LR,
        baseline="within_group",
        epsilon=relative.EPS,
        minimum=relative.MINIMUM,
        sampler="fresh",
        stream=relative.STREAM,
        checkpoints=list(CHECKS),
        script={s.name: digest(s) for s in scripts},
        context=digest(root / "train.npz"),
    )
    fixed = json.loads((root / "fixed" / "config.json").read_text())
    assert all(
        cfg[k] == fixed[k]
        for k in [
            "train",
            "batch",
            "group",
            "rate",
            "checkpoints",
            "arms",
            "context",
            "sampler",
        ]
    )
    assert all(cfg["script"][k] == v for k, v in fixed["script"].items())
    if not args.test:
        assert all(cfg[k] == fixed[k] for k in ["seeds", "steps"])
    driver.setup(dest, cfg)
    driver.emit(dest / "math.json", relative.tests())
    with Replay("train", args.workers) as v1, patch.object(
        driver, "draw", relative.draw
    ), patch.object(driver, "update", relative.update):
        model = load_model()
        ctx = load("train")
        info = v1.ready()
        assert (
            json.loads((root / "fixed/score-meta.json").read_text())["sha"]
            == info["sha"]
        )
        driver.emit(dest / "score-meta.json", info)
        for seed in cfg["seeds"]:
            driver.train(
                dest, seed, cfg["steps"], model, ctx, v1, block=2 if args.test else 25
            )
    print("DONE", cfg["seeds"], flush=True)


if __name__ == "__main__":
    main()
