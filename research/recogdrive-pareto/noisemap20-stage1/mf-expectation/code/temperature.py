"""What remains of the stochastic-policy gain after a scalar entropy adjustment?"""
import argparse
from pathlib import Path
import numpy as np
from held_policy import BASE, weights, ARMS, SEEDS, get_prob, write_json
from stats import average, checked, distributions
from router_lab import context
from panels import bootstrap


def sm(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def h(p):
    return -np.sum(p * np.log(np.maximum(p, 1e-300)), -1)


def fit(run):
    with np.load(BASE / "train.npz") as d:
        x, b = context(dict(pi=sm(d["logits"].astype(float))))
    assert len(x) == 570
    v = weights(run)[:, -1:]
    target = h(get_prob(v, x, b)[:, :, 0]).mean(0)
    assert target.shape == (3, 4)
    a = np.zeros_like(target)
    c = np.ones_like(target) * 16
    for _ in range(55):
        u = (a + c) / 2
        y = h(sm(b[:, None, None] * u[None, :, :, None])).mean(0)
        a = np.where(y >= target, u, a)
        c = np.where(y < target, u, c)
    inv = (a + c) / 2
    assert np.all(inv > 0)
    np.testing.assert_allclose(
        h(sm(b[:, None, None] * inv[None, :, :, None])).mean(0), target, atol=1e-12
    )
    return dict(train_entropy=target.tolist(), beta=inv.tolist())


def prepare(root, dest, name):
    run = BASE / name
    setting = fit(run)
    inv = np.array(setting["beta"])
    for f in ["cal", "eval"]:
        d = checked(root, f)
        p = distributions(run, f, d)
        a = p[:, :, 0]
        b = p[:, :, -1]
        q = sm(np.log(a) * inv[None, :, :, None])
        assert np.array_equal(a.argmax(-1), q.argmax(-1))
        values = d["values"]
        groups = d["logs"]
        n = len(groups)
        unique = np.unique(groups)
        cols = {}
        for label, u in [("initial", a), ("trained", b), ("temperature", q)]:
            cols[label + "_entropy"] = h(u)
            for k in ["R", "F", "PDMS", "FP"]:
                cols[label + "_" + k] = np.einsum("nsaz,nz->nsa", u, values[k].mean(1))
        for k in ["R", "F", "PDMS", "FP"]:
            cols["trained_minus_temperature_" + k] = (
                cols["trained_" + k] - cols["temperature_" + k]
            )
            cols["temperature_minus_initial_" + k] = (
                cols["temperature_" + k] - cols["initial_" + k]
            )
            cols["trained_minus_initial_" + k] = (
                cols["trained_" + k] - cols["initial_" + k]
            )
        z0 = a.argmax(-1)
        z1 = b.argmax(-1)
        rows = np.arange(n)[:, None, None]
        switch = z0 != z1
        cols["switch"] = switch
        cols["largest_probability"] = b.max(-1)
        cols["p_at_old_top"] = np.take_along_axis(b, z0[..., None], axis=-1)[..., 0]
        for key, out in [("execution", d["y"]), ("feasibility", values["F"])]:
            matrix = (out[:, :, :, None] != out[:, :, None, :]).mean(1)
            cols["different_" + key] = matrix[rows, z0, z1]
            assert np.all(cols["different_" + key] <= switch)
        raw = np.stack(list(cols.values()), axis=-1)
        logs = np.stack([raw[groups == g].mean(0) for g in unique])
        B = bootstrap(len(unique), 3)
        draws = (B @ logs.reshape(len(unique) * 3, -1)).reshape(len(B), 4, -1)
        ci = np.quantile(draws, [0.025, 0.975], axis=0)
        est = logs.mean((0, 1))
        per_seed = logs.mean(0)
        stats = {}
        for i, k in enumerate(ARMS):
            body = {
                key: dict(
                    mean=float(est[i, j]),
                    low=float(ci[0, i, j]),
                    high=float(ci[1, i, j]),
                    seeds=per_seed[:, i, j].tolist(),
                )
                for j, key in enumerate(cols)
            }
            matrix = np.bincount(
                (z0[:, :, i] * 8 + z1[:, :, i]).ravel(), minlength=64
            ).reshape(8, 8)
            assert int(matrix.sum()) == n * 3
            stats[k] = dict(values=body, request_transitions=matrix.tolist())
            if i == 0:
                print(
                    name,
                    f,
                    k,
                    [
                        (
                            key,
                            [
                                round(body[key][s] * 100, 4)
                                for s in ["mean", "low", "high"]
                            ],
                        )
                        for key in [
                            "trained_minus_temperature_R",
                            "temperature_minus_initial_R",
                            "different_feasibility",
                        ]
                    ],
                )
                print(
                    "switch",
                    [
                        (int(j), int(l), int(matrix[j, l]))
                        for j, l in np.ndindex(8, 8)
                        if j != l and matrix[j, l]
                    ],
                )
        write_json(
            dest / (f + "-" + name + "-temperature.json"),
            dict(
                training=setting, frames=n, logs=len(unique), arms=stats, draws=len(B)
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("name", choices=["fixed", "relative"])
    prepare(**vars(p.parse_args()))
