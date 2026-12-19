"""An offline observation-only probe. Targets come from the development fold only."""
import argparse, hashlib, json, os
from pathlib import Path
import numpy as np
from route_loss import pick, metrics, estimate, root, group

LAMBDA = 0.01


def features(p):
    assert p.ndim == 2 and p.shape[1] == 8 and np.all(p >= 0)
    np.testing.assert_allclose(p.sum(1), 1.0, atol=2.0e-6)
    return np.column_stack([p, np.log(p.clip(np.exp(-8.0), 1.0)) / 8])


def fit(p, target):
    x = features(p)
    y = target
    assert x.shape == (128, 16) and y.shape == (128, 8)
    mx, my = x.mean(0), y.mean(0)
    xc = x - mx
    a = xc.T @ xc / len(x) + LAMBDA * np.eye(x.shape[1])
    v = xc.T @ (y - my) / len(x)
    w = np.linalg.solve(a, v)
    np.testing.assert_allclose(a @ w, v, atol=1.0e-10)
    return w, mx, my


def infer(p, model):
    w, mx, my = model
    scores = (features(p) - mx) @ w + my
    return dict(
        observed=p.argmax(-1),
        fixed=np.full(len(p), my.argmax()),
        linear=pick(scores, p),
    )


def table(policies, values, g):
    r = {}
    for name, z in policies.items():
        d = {}
        for metric, raw in values.items():
            a = raw[np.arange(len(g))[:, None], np.arange(raw.shape[1]), z[:, None]]
            d[metric] = a.mean(1)
        d["switch"] = (z != policies["observed"]).astype(float)
        r[name] = d
    for a, b in [("linear", "observed"), ("fixed", "observed"), ("linear", "fixed")]:
        r[a + "_minus_" + b] = {k: x - r[b][k] for k, x in r[a].items()}
    return {k: estimate(v, g) for k, v in r.items()}


def run(d, save):
    dev = (d["fold"] == 1) & (d["turn"] == 0)
    test = d["fold"] == 2
    logs = group[d["row"]]
    assert dev.sum() == 128 and test.sum() == 320
    assert len(np.unique(logs[dev])) == 12 and len(np.unique(logs[test])) == 13
    assert not set(logs[dev]) & set(logs[test])
    assert len(np.unique(d["row"])) == len(logs)
    p = d["pi"].astype(float)
    target = metrics(d, dev)["R"][:, 81:].reshape(128, 8, 8).mean(1)
    model = fit(p[dev], target)
    signature = hashlib.sha256(
        b"".join(np.ascontiguousarray(v).tobytes() for v in model)
    ).hexdigest()
    path = save.with_suffix(".npz")
    np.savez(path, w=model[0], mx=model[1], my=model[2])
    result = dict(
        dev=128,
        logs=12,
        penalty=LAMBDA,
        targets=8192,
        model=signature,
        mean_by_class=model[2].tolist(),
        norm=float(np.linalg.norm(model[0])),
    )
    for k, layer in enumerate(["natural", "turn"]):
        hold = test & (d["turn"] == k)
        n = int(hold.sum())
        choices = infer(p[hold], model)
        for j in range(n):
            # The deployment input for this row is just one observation probability vector.
            single = infer(p[hold][j : j + 1], model)
            assert all(single[a][0] == z[j] for a, z in choices.items())
        values = metrics(d, hold)
        control = {k: v[:, :16].reshape(n, 2, 8) for k, v in values.items()}
        pool = {k: v[:, 81:].reshape(n, 8, 8) for k, v in values.items()}
        result[layer] = dict(
            frames=n,
            logs=int(len(np.unique(logs[hold]))),
            counts={
                k: np.bincount(z, minlength=8).tolist() for k, z in choices.items()
            },
            switch_frames=int((choices["linear"] != choices["observed"]).sum()),
            control=table(choices, control, logs[hold]),
            rotation=table(choices, pool, logs[hold]),
        )
    return result


def analyze(epoch, dest):
    dest.mkdir(exist_ok=True, parents=True)
    for a in ["D0-19", "high-D0-19", "D10-19"]:
        base = root if not a.startswith("high-") else Path(os.environ["QROOT"])
        f = base / "curves" / str(epoch) / a.removeprefix("high-") / "private.npz"
        with np.load(f) as x:
            data = {k: x[k] for k in ["row", "fold", "turn", "pi", "score", "y", "F"]}
        result = run(data, dest / a)
        x = result["natural"]
        print(a, x["switch_frames"], x["counts"]["linear"])
        for method in ("control", "rotation"):
            q = x[method]
            print(
                method,
                [
                    round(100 * q[k]["R"]["estimate"], 3)
                    for k in ("observed", "fixed", "linear")
                ],
                [
                    [
                        name,
                        *[
                            round(100 * q["linear_minus_observed"][name][f], 2)
                            for f in ("estimate", "low", "high")
                        ],
                    ]
                    for name in ["R", "F", "PDMS"]
                ],
            )
        (dest / (a + ".json")).write_text(
            json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n"
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("epoch", type=int)
    ap.add_argument("out", type=Path)
    opt = ap.parse_args()
    analyze(opt.epoch, opt.out)
