"""Fit one local head using pre-scored train-only arrays. No test data required."""

from pathlib import Path
import argparse
import numpy as np
import torch
from heads import targets, labels, fit, get_x, normalize, net_predict, decide


def train(data, seed, method):
    x, z = get_x(data)
    norm = {
        key + suffix: stat
        for key, v in [("x", x), ("z", z)]
        for suffix, stat in [("m", v.mean(0)), ("s", np.maximum(v.std(0), 1.0e-4))]
    }
    xx, zz = [
        normalize(v, norm[k + "m"], norm[k + "s"]) for k, v in [("x", x), ("z", z)]
    ]
    scores = data["score"]
    assert (
        scores.shape == (len(x), 16, 7)
        and np.isfinite(scores).all()
        and 0 <= scores.min() <= scores.max() <= 1.000001
    )
    u = targets(scores, data["plan"], data["st"])[0][0]
    alt, pairs, stats = labels(scores, u)
    use_margin = method in ["reserve", "joint"]
    use_pairs = method in ["boundary", "joint"]
    model = fit(xx, zz, alt if use_margin else u, pairs if use_pairs else None, seed)
    return model, norm, stats


def predict(model, norm, data):
    x, z = get_x(data)
    xx, zz = [
        normalize(v, norm[k + "m"], norm[k + "s"]) for k, v in [("x", x), ("z", z)]
    ]
    return decide(net_predict([model], xx, zz), "mean")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("train", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--seed", type=int, default=90312)
    ap.add_argument(
        "--method",
        choices=["control", "reserve", "boundary", "joint"],
        default="reserve",
    )
    a = ap.parse_args()
    torch.set_num_threads(1)
    a.output.mkdir(parents=True, exist_ok=False)
    with np.load(a.train, allow_pickle=False) as data:
        model, norm, counts = train(data, a.seed, a.method)
    print(counts)
    torch.save(model.state_dict(), a.output / "head.pt")
    np.savez(a.output / "norm.npz", **norm)
