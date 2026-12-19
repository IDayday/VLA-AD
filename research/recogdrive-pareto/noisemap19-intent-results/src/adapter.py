"""Sparse endpoint supervision, fixed C2 geometry and longitudinal residual adapters."""

from common19 import *
from retime import dist

names = [
    "GT",
    "multi",
    "discrete",
    "physical",
    "relative",
    "meters_given",
    "u_only",
    "shuffled",
    "flow",
    "source_code",
    "smooth",
    "solver",
    "raw",
    "shift",
]
methods = [
    "relative",
    "project",
    "dense",
    "physical",
    "raw",
    "solver",
    "discrete",
    "flow",
]
budgets = [1, 4, 16, 64]


def fit(x, y, reg=0.015):
    mean = x.mean(0)
    sd = x.std(0).clip(1e-5)
    z = (x - mean) / sd

    def plus(x):
        return np.column_stack([np.ones(len(x)), x])

    q = plus(z)
    w = np.linalg.solve(q.T @ q + len(q) * reg * np.eye(q.shape[1]), q.T @ y)
    w[1:] /= sd.reshape((-1,) + (1,) * (w.ndim - 1))
    w[0] -= mean @ w[1:]
    return w


def apply(x, w):
    return w[0] + x @ w[1:]


def features(x, u, meters, p, kind):
    n = len(p)
    z = dist(p)
    if kind == "project":
        u = (u > 0.5).astype(float)
        kind = "relative"
    code = 2 * u - 1
    if kind in ["GT", "multi", "physical", "meters_given"]:
        code = code * 0
    if kind in ["GT", "multi", "discrete", "u_only"]:
        meters = meters * 0
    if kind == "discrete":
        code = np.where(u > 0.5, 1.0, -1.0)
    if kind == "smooth":
        code = np.tanh(code * 1.5) / np.tanh(1.5)
    return np.column_stack((x, z, code, meters, code * x[:, 0], code * z))


def fitall():
    a = get(W / "acohort.json")
    meta = get(W / "roadmeta.json")
    b = load(W / "a_base", a["all"], "p", "obs", "vis", "v")
    assert [r["idx"] for r in a["fit"]] == b["idx"][32:144].tolist()
    x = np.column_stack([b["v"], b["obs"], b["vis"]])
    yr = []
    goal = []
    gt = []
    for r in a["all"]:
        with np.load(W / "roads" / f"{r['idx']}.npz") as z:
            e = meta[str(r["idx"])]["ends"]
            yr.append(z["y"][e])
            goal.append(z["plan"][e])
            gt.append(z["plan"][-1])
    yr, goal, gt = map(np.array, (yr, goal, gt))
    train = np.arange(32, 144)
    # Group cross fitting makes training coordinates independent of that log's bounds.
    logs = np.unique(list(map(group, a["fit"])), return_inverse=True)[1].ravel()
    interval = np.zeros_like(yr)
    for f in range(5):
        hold = train[logs % 5 == f]
        other = train[logs % 5 != f]
        interval[hold] = apply(x[hold], fit(x[other], yr[other], 0.25))
    w0 = fit(x[train], yr[train], 0.25)
    test = np.r_[0:32, 144:256]
    interval[test] = apply(x[test], w0)
    interval = np.sort(interval.clip(0), axis=1)
    heads = {}
    for s in range(3):
        g = np.random.default_rng(88150 + s)
        ids = np.repeat(train, 16)
        u = np.concatenate([g.permutation([0, 1] * 8) for i in train])
        p = b["p"][ids, g.integers(16, size=len(ids))]
        for kind in [
            "GT",
            "multi",
            "discrete",
            "physical",
            "relative",
            "u_only",
            "smooth",
        ]:
            y = gt[ids] if kind == "GT" else goal[ids, u]
            meters = yr[ids, u] if kind == "physical" else interval[ids, u]
            phi = features(x[ids], u, meters, p, kind)
            heads[kind + str(s)] = fit(phi, y - dist(p))
        # One linear flow step in arc space, conditional source and matched coupling.
        noise = g.standard_normal(len(ids))
        for kind in ["flow", "source_code"]:
            src = interval[ids, u] + noise
            phi = np.column_stack([x[ids], src, dist(p)])
            heads[kind + str(s)] = fit(phi, goal[ids, u] - src)
    np.savez(W / "adapters.npz", **heads, range_head=w0)
    np.savez(
        W / "context.npz",
        x=x[test],
        bounds=interval[test],
        truth=yr[test],
        p=b["p"][test],
        idx=b["idx"][test],
    )


def predict(kind, s, x, range_, p, u, eps, given=None):
    u = np.array(u).astype(float)
    if kind == "raw":
        return np.zeros(len(p))
    if kind in ["project", "source_code"]:
        u = (u > 0.5).astype(float)
    if kind == "shuffled":
        u = 1 - u
    meters = range_[0] + np.diff(range_)[0] * u
    if given is not None:
        meters = given
    if kind == "solver":
        return meters - dist(p)
    t = np.broadcast_to(x, (len(p), len(x)))
    if kind in ["flow", "source_code"]:
        src = meters + eps
        return (
            src
            + apply(np.column_stack([t, src, dist(p)]), heads[kind + str(s)])
            - dist(p)
        )
    k = dict(
        project="relative",
        shuffled="relative",
        dense="relative",
        meters_given="physical",
    ).get(kind, kind)
    return apply(features(t, u, meters, p, k), heads[k + str(s)])


if __name__ == "__main__":
    fitall()
