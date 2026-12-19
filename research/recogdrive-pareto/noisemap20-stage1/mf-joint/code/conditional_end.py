"""Compare conditional Gaussian and identity noise policies with the same route, keys, and one draw."""
from pathlib import Path
import argparse
import numpy as np
from panels import bootstrap
from stats import checked, distributions, average, deltas
from held_policy import ARMS, SEEDS, BASE, write_json
from repeated import get_h


def contrast(x, labels, logs):
    unique = np.unique(logs)
    raw = np.stack([x[logs == g].mean(0) for g in unique])
    mean = raw.mean((0, 1))
    byseed = raw.mean(0)
    b = bootstrap(len(unique), 3)
    draws = (b @ raw.reshape(len(unique) * 3, -1)).reshape(len(b), 4, -1)

    def summarize(center, sample):
        bounds = np.quantile(sample, [0.025, 0.975], axis=0)
        return {
            k: dict(mean=float(point), low=float(lo), high=float(hi))
            for k, point, lo, hi in zip(labels, center, *bounds)
        }

    return {
        name: dict(
            mean=summarize(mean[i], draws[:, i]),
            minus_iid=summarize(mean[i] - mean[0], draws[:, i] - draws[:, 0]),
            seeds={k: byseed[:, i, j].tolist() for j, k in enumerate(labels)},
        )
        for i, name in enumerate(ARMS)
    }


def compute(root, dest, fold):
    d = checked(root, fold)
    p = distributions(BASE / "joint", fold, d)[:, :, -1]
    b = distributions(BASE / "fixed", fold, d)[:, :, -1]
    ref = d["values"]
    n = len(d["logs"])
    # All policies share eta, including those using different learned h.
    results = {"standard": d["meta"]}
    a = {k: np.empty((n, 3, 4, 32, 8)) for k in ref}
    for i, s in enumerate(SEEDS):
        for j, name in enumerate(ARMS):
            tag = str(s) + "-" + name
            q = checked(root, fold, tag)
            np.testing.assert_array_equal(q["h"], get_h(BASE / "joint", s, name))
            np.testing.assert_array_equal(q["logs"], d["logs"])
            results[tag] = q["meta"]
            for k, v in q["values"].items():
                a[k][:, i, j] = v
    write_json(dest / (fold + "-reference.json"), results)
    for which in ["top1", "soft"]:
        policy = lambda prob: np.eye(8)[prob.argmax(-1)] if which == "top1" else prob
        pi = policy(p)

        def get(v, t):
            return np.einsum("nsaz,nsakz->nsak", t, v)

        real = {k: get(v, pi) for k, v in a.items()}
        reset = {k: get(v[:, None, None], pi) for k, v in ref.items()}
        fixed = {k: get(v[:, None, None], policy(b)) for k, v in ref.items()}
        diff = lambda x, y: {k: x[k] - y[k] for k in x}
        table = dict(frames=n, logs=len(np.unique(d["logs"])), samples=32, policy=which)
        for label, data in [
            ("joint", real),
            ("reset", reset),
            ("fixed", fixed),
            ("noise", diff(real, reset)),
            ("route", diff(reset, fixed)),
            ("total", diff(real, fixed)),
        ]:
            output = contrast(
                np.stack([m.mean(-1) for m in data.values()], axis=-1),
                list(data),
                d["logs"],
            )
            table[label] = dict(arms=output, per_key=deltas(data["R"], d["logs"]))
            if fold == "eval" and label in ("noise", "total"):
                print(
                    fold,
                    which,
                    label,
                    [
                        [
                            round(v["mean"]["R"][r] * 100, 4)
                            for r in ["mean", "low", "high"]
                        ]
                        for v in output.values()
                    ],
                    flush=True,
                )
        write_json(dest / (fold + "-" + which + "-means.json"), table)


if __name__ == "__main__":
    k = argparse.ArgumentParser()
    k.add_argument("root", type=Path)
    k.add_argument("dest", type=Path)
    a = k.parse_args()
    a.dest.mkdir(exist_ok=True, parents=True)
    for fold in ["cal", "eval"]:
        compute(a.root, a.dest, fold)
