"""Use training observations only to evaluate rankings and two-key repeatability."""
import argparse, json, os
from pathlib import Path
import numpy as np
from value_head import checked_rows, targets, ridge
from swap_router import archive, HEAD, digest


def read_json(file):
    return json.loads(file.read_text().strip().splitlines()[-1])


def pipeline(work, epoch):
    import torch

    root = Path(os.environ["P1"])
    path, sha = archive(root, "D0", 19, epoch)
    state = torch.load(path, weights_only=False, map_location="cpu")["state_dict"]
    src = work / "fit-2048"
    with np.load(src / "returns.npz", allow_pickle=False) as data:
        assert data["sha"].item() == sha
        ids = data["ids"]
        np.testing.assert_array_equal(ids, checked_rows(root / "design", 2048, 1729))
        h, s, f, y = [data[k] for k in ["hidden", "scores", "F", "executed"]]
    with np.load(work / "fit-16/returns.npz", allow_pickle=False) as q:
        for k, v in dict(ids=ids, hidden=h, scores=s, F=f, executed=y).items():
            np.testing.assert_allclose(q[k], v[:16], atol=1e-6, rtol=1e-6)
    assert h.shape == (2048, 192) and np.isfinite(h).all()

    def logits(st):
        return (
            h.astype(float) @ st[HEAD + "route.3.weight"].numpy().astype(float).T
            + st[HEAD + "route.3.bias"].numpy()
        )

    native = logits(state).argmax(-1)
    t = targets(s, f, y)
    out = dict(
        arm="D0",
        seed=19,
        epoch=epoch,
        source=sha,
        frames=len(h),
        rows=2048 * 16,
        keys=[401, 402],
        exact_check={},
        swaps={},
        folds=[],
        objectives={},
        training_digest=digest(src / "returns.npz"),
    )
    for arm in ["D0", "D10"]:
        info = read_json(work / (arm + "-swap.log"))
        assert digest(work / (arm + "hr.ckpt")) == info["evaluation_sha256"]
        assert info["source"]["epoch"] == epoch and info["source"]["arm"] == arm
        out["swaps"][arm] = info
    for name in ["PDMS", "R"]:
        path = src / ("fit-" + name + ".ckpt")
        info = read_json(src / (name + ".log"))
        assert info["source_sha"] == sha and digest(path) == info["checkpoint_sha"]
        assert (
            info["ridge"] == 0.1 and info["epoch"] == epoch and info["scored"] == 32768
        )
        final = torch.load(path, map_location="cpu", weights_only=True)
        assert final["evaluation_only"]
        st = final["state_dict"]
        assert st.keys() == state.keys()
        changed = sorted(
            k
            for k in state
            if not torch.equal(
                state[k].contiguous().view(-1).view(torch.uint8),
                st[k].contiguous().view(-1).view(torch.uint8),
            )
        )
        assert changed == [HEAD + "route.3.bias", HEAD + "route.3.weight"]
        W, b = ridge(h, t[name], 0.1)
        deviation = float(abs(logits(st) - (h @ W.T + b)).max())
        assert deviation < 1.0e-5
        out["exact_check"][name] = dict(
            **info, changed=changed, affine_max_error=deviation
        )
    group = np.load(root / "design/group.npy")[ids]
    logs = np.unique(group)
    fold = np.random.default_rng(1729).permutation(logs)
    folds = np.array_split(fold, 5)
    pred = {k: np.zeros((2048, 8)) for k in ["R", "PDMS"]}
    constant = {k: np.zeros((2048, 8)) for k in pred}
    used = np.zeros(len(h), int)
    for gids in folds:
        ix = np.isin(group, gids)
        used[ix] += 1
        assert not set(group[ix]).intersection(group[~ix])
        out["folds"].append(dict(test=int(ix.sum()), logs=len(gids)))
        for name in pred:
            W, b = ridge(h[~ix], t[name][~ix], 0.1)
            pred[name][ix] = h[ix] @ W.T + b
            constant[name][ix] = t[name][~ix].mean(0)
    assert (used == 1).all()

    def average(v):
        return float(np.mean([v[group == r].mean() for r in logs]))

    def select(v, z):
        return v[np.arange(len(z)), z]

    def assess(z):
        return {
            **{k: average(select(x, z)) for k, x in t.items()},
            "switch": average(z != native),
            "histogram": np.bincount(z, minlength=8).tolist(),
        }

    for name, forecast in pred.items():
        truth = t[name]
        by_draw = s[..., 0] * (f if name == "R" else 1)
        mean_choice = truth.argmax(-1)
        left, right = by_draw.argmax(2).T
        forecast_choice = forecast.argmax(-1)
        margin = np.take_along_axis(truth, forecast.argsort(1)[:, ::-1], axis=1)
        order = forecast[:, :, None] - forecast[:, None, :]
        diffs = truth[:, :, None] - truth[:, None, :]
        valid = (abs(diffs) > 1e-6) & np.triu(np.ones((8, 8), dtype=bool), 1)
        num = (valid & (order * diffs > 0)).sum((1, 2))
        den = valid.sum((1, 2))
        cross = (select(by_draw[:, 0], right) + select(by_draw[:, 1], left)) / 2
        out["objectives"][name] = dict(
            n_logs=len(logs),
            order_trials=int(den.sum()),
            order_correct=int(num.sum()),
            log_pair_accuracy=average(
                np.divide(num, den, out=np.zeros_like(num, dtype=float), where=den > 0)
            ),
            no_order=int((den == 0).sum()),
            error=average((forecast - truth) ** 2),
            constant_error=average((constant[name] - truth) ** 2),
            ranking_hits=average(truth.max(-1) - margin[:, 0] < 1e-6),
            gap_to_in_sample_best=average(truth.max(-1) - margin[:, 0]),
            same_key_best=average(by_draw.max(-1)),
            cross_key=average(cross),
            mean_best=average(truth.max(-1)),
            overlap=average(left == right),
            mean_top1=average(mean_choice == forecast_choice),
            native=assess(native),
            constant=assess(constant[name].argmax(-1)),
            estimated=assess(forecast_choice),
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("epoch", type=int)
    a = p.parse_args()
    res = pipeline(a.work, a.epoch)
    (a.work / "fold-check.json").write_text(
        json.dumps(res, indent=2, allow_nan=False) + "\n"
    )
    for k, q in res["objectives"].items():
        print(
            k,
            q["error"],
            q["constant_error"],
            q["estimated"][k],
            q["native"][k],
            q["cross_key"],
        )
