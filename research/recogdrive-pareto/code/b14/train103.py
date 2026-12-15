"""Train and evaluate one bounded phase per torchrun. No V2 reward or V2 selection."""

from core import *
import math, gc, os, tempfile, hashlib
from test_inference import load_features, ThreadPoolExecutor
from navsim.common.dataclasses import Trajectory
from navsim.evaluate.pdm_score import pdm_score
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import (
    PDMSimulator,
)
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from dataclasses import asdict

N = 103288
EPOCH = 1614
S = 12139900


def schedule(epoch):
    order = np.random.default_rng(793010 + epoch).permutation(N)
    return np.concatenate([order, order[:8]]).reshape(EPOCH, 4, 16)


def recipe(epoch):
    return 1.0e-5 + 4.5e-5 * (1.0 + math.cos(math.pi * epoch / 20)), 0.10 - 0.05 * min(
        epoch / 5.0, 1.0
    )


def save_state(m, opt, dest, arm, step, choice):
    # Only a single rolling optimizer checkpoint per arm. Actor-only snapshots are separate.
    actor = {
        k: v.detach().cpu()
        for k, v in m.state_dict().items()
        if not k.startswith("old_policy.")
    }
    assert len(actor) == 347
    tmp = dest.with_suffix(".part")
    torch.save(
        dict(
            arm=arm,
            actor=actor,
            optimizer=opt.state_dict(),
            step=step,
            seed=S,
            choice=choice,
        ),
        tmp,
    )
    tmp.replace(dest)


def resume(m, opt, dest, arm, choice):
    if not dest.exists():
        return 0
    x = retry(lambda: torch.load(dest, weights_only=True, map_location="cpu"))
    assert x["arm"] == arm and x["choice"] == choice and x["seed"] == S
    missing, extra = m.load_state_dict(x["actor"], strict=False)
    assert not extra and all(k.startswith("old_policy.") for k in missing)
    opt.load_state_dict(x["optimizer"])
    return int(x["step"])


def load_test(r):
    h, hist, status = load_features(r)
    file = (
        METRICS.parent
        / "metric_cache"
        / r["log"]
        / "unknown"
        / r["token"]
        / "metric_cache.pkl"
    )
    c = retry(lambda: pickle.loads(lzma.decompress(file.read_bytes())))
    return h, hist, status, c
