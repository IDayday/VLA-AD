"""Cross-fit on archived training paths plus newly pooled visual observations."""

from common19 import *
from rect_ic import arrays


def train():
    rr = samples["fit"]
    a = load(W / "visual", rr, "vis", "obs")
    b = load(X / "cross/fit", rr, "mu", "score", "obs")
    assert np.array_equal(a["obs"], b["obs"])
    allw = {}
    for seed in range(3):
        u = np.stack([arrays(r, "cross", 31110 + seed) for r in rr])[
            :, 64:80, 4
        ].reshape(len(rr), 4, 2, 2, 24)
        sel = slice(seed * 96 + 64, seed * 96 + 80)
        y = b["score"][:, sel, 0].reshape(len(rr), 4, 2, 2)
        g = (
            (y[:, :, 0] - y[:, :, 1]).sum(-1)[..., None]
            * (u[:, :, 0, 0] - u[:, :, 1, 0])
            / 4
        )
        x = np.concatenate([a["obs"], a["vis"]], -1)
        for shift in [0, 2]:
            prefix = np.roll(b["mu"][:, sel, 3][:, ::4], shift, axis=1)
            z = (
                np.concatenate([np.repeat(x[:, None], 4, 1), prefix], 2)
                .reshape(-1, 68)
                .astype(float)
            )
            mean = z.mean(0)
            sd = z.std(0).clip(0.0001)
            phi = np.column_stack((np.ones(len(z)), (z - mean) / sd))
            w = np.linalg.solve(
                phi.T @ phi + 0.1 * len(z) * np.eye(69), phi.T @ g.reshape(-1, 24)
            )
            w[1:] /= sd[:, None]
            w[0] -= mean @ w[1:]
            allw[f"vis{seed}_{shift}"] = w
    np.savez(W / "vweights.npz", **allw)


if __name__ == "__main__":
    train()
