"""One frozen ridge update. No future inputs at deployment."""

from split_ic import *
from rect_ic import arrays
from data19 import join, ok, bootstrap, logs
from mechanisms import crossed
import time

types = ["static", "prefix", "shuffled", "placebo", "variance"]


def extract(part):
    rr = get(X / "samples.json")[part]
    root = X / "cross" / part
    files = sorted(root.glob("*.npz"))
    assert len(files) == 16
    data = join(
        [
            {k: q[k] for k in ["idx", "token", "obs", "score", "mu", "native", "error"]}
            for f in files
            for q in [np.load(f)]
        ],
        rr,
    )
    assert data["native"].max() < 0.001 and data["error"].max() < 0.001
    return rr, data


def raw(rr, method, seed):
    return np.stack([arrays(r, method, seed) for r in rr]).reshape(len(rr), 96, 6, 24)


def rect(y, u):
    n = len(y)
    y = y.reshape(n, 6, 2, 2, 2, 2)
    w = np.stack([u[:, j * 16 : (j + 1) * 16, j] for j in range(6)], 1).reshape(
        n, 6, 2, 2, 2, 2, 24
    )
    assert np.array_equal(w[..., 0, :], w[..., 1, :])
    assert np.array_equal(y[:, 5, ..., 0], y[:, 5, ..., 1])
    return crossed(y, w[..., 0, :])


def features(obs, mu):
    return np.concatenate(
        [np.broadcast_to(obs[:, None], (*mu.shape[:2], 20)), mu], -1
    ).astype(float)


def ridge(phi, target):
    phi = phi.reshape(-1, 44)
    z = phi.mean(0)
    scale = phi.std(0).clip(0.03)
    x = np.column_stack([np.ones(len(phi)), (phi - z) / scale])
    w = np.linalg.solve(
        x.T @ x + 0.1 * len(phi) * np.eye(45), x.T @ target.reshape(-1, 24)
    )
    w[1:] /= scale[:, None]
    w[0] -= z @ w[1:]
    return w


def unit(y):
    n = np.linalg.norm(y, axis=-1, keepdims=True)
    return np.where(n > 1e-14, y / n.clip(1e-14), np.eye(1, 24))


def prep(part):
    rr, d = extract(part)
    rows = []
    mom = []
    for m, method in enumerate(("cross", "plain")):
        for seed in range(3):
            u = raw(rr, method, 31110 + m * 10 + seed)
            sl = slice((3 * m + seed) * 96, (3 * m + seed + 1) * 96)
            y = d["score"][:, sl, 0]
            mu = d["mu"][:, sl]
            if not m:
                mom.append(rect(y, u))
            z = np.zeros((len(rr), 96, 24), "f")
            rng = np.random.default_rng(31700 + seed)
            for j in range(6):
                ix = slice(16 * j, 16 * (j + 1)) if not m else slice(None)
                a = u[:, ix, j].astype(float)
                s = y[:, ix]
                h = z[:, ix] if not j else mu[:, ix, j - 1]
                for t, name in enumerate(types):
                    h1 = h
                    if t == 0:
                        h1 = np.zeros_like(h)
                    if t == 2:
                        h1 = np.roll(h, len(h[0]) // 2, axis=1)
                    if t == 3:
                        h1 = rng.normal(size=h.shape)
                    phi = features(d["obs"], h1)
                    b = ((a * a - 1) / np.sqrt(2)) if t == 4 else a
                    if not m:
                        ys = s.reshape(len(s), 4, 2, 2)
                        bs = b.reshape(len(s), 4, 2, 2, 24)
                        g = (
                            (ys[:, :, 0] - ys[:, :, 1]).sum(-1)[..., None]
                            * (bs[:, :, 0, 0] - bs[:, :, 1, 0])
                            / 4
                        )
                        phi = phi[:, ::4]
                    else:
                        g = b * (s - s.mean(1, keepdims=True))[..., None] * (96 / 95)
                    key = f"{method}_{seed}_{j}_{name}"
                    if part == "fit":
                        rows.append((key, ridge(phi, g)))
                    else:
                        w = weights[key]
                        coef = phi @ w[1:] + w[0]
                        est = (g * unit(coef)).sum(-1).mean(-1)
                        rows.append((key, est))
    return dict(rows), mom


if __name__ == "__main__":
    start = time.monotonic()
    weights, hm = prep("fit")
    np.savez(X / "weights.npz", **weights)
    pred, cm = prep("cal")
    np.savez(X / "pred.npz", **pred)
    rr, d = extract("pilot")
    u = raw(rr, "cross", 31100)
    diag = {}
    for k, y in [
        ("pdms", d["score"][:, :, 0]),
        ("fxep", ok(d["score"]) * d["score"][:, :, 3]),
    ]:
        tab = rect(y, u)
        for name, v in tab.items():
            diag[k + "_" + name] = v
    np.savez(X / "diag.npz", **diag)
    choices = {}
    for method in ["cross", "plain"]:
        scores = {
            f"{j}_{t}": float(
                np.mean([pred[f"{method}_{i}_{j}_{t}"] for i in range(3)])
            )
            for j in range(6)
            for t in ("static", "prefix", "variance")
        }
        choices[method] = dict(best=max(scores, key=scores.get), cal=scores)
    choices["max_T"] = int(diag["pdms_T"].mean(0).argmax())
    choices["max_variance"] = int(
        d["score"][:, :, 0].reshape(len(rr), 6, 16).var(-1).mean(0).argmax()
    )
    dump(X / "choice.json", choices)
    print(
        "choices",
        choices["cross"]["best"],
        choices["plain"]["best"],
        time.monotonic() - start,
    )
