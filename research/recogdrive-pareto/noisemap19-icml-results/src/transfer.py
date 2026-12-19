"""Mechanism transfer controls. No ReCogDrive weights in these environments."""

from split_ic import *
from mechanisms import crossed
from multiprocessing import get_context
import sys, time, math


def car(seed, w, interaction=True):
    # Point masses at perpendicular intersection. Opponent reacts to arrival order.
    g = np.random.default_rng(seed)
    start = g.uniform(13, 29, 2)
    pace = g.uniform(5, 11, 2)
    x, y = [np.full(len(w), t) for t in start]
    v, o = [np.full(len(w), t) for t in pace]
    a = x.copy()
    crash = np.zeros(len(x), bool)
    obs = []
    for j in range(30):
        tau = x / v.clip(0.1)
        tb = y / o.clip(0.1)
        if j % 10 == 0:
            obs.append(np.column_stack([x, y, v, o]) / 20)
        noise = w[:, j // 10]
        avoid = (
            (tau > tb - 0.3 + 0.35 * noise[:, 1])
            & (y > -3)
            & (x > 0)
            & (abs(tau - tb) < 1.1)
        )
        dv = np.where(avoid, -4.0, 1.0) + 1.7 * noise[:, 0]
        do = np.where(
            (tb > tau + 0.25)
            & (abs(tb - tau) < 1.45)
            & (x > -3)
            & (y > 0)
            & interaction,
            -3.0,
            0.3,
        )
        v = (v + 0.1 * dv).clip(1, 14)
        o = (o + 0.1 * do).clip(1, 14)
        x -= 0.1 * v
        y -= 0.1 * o
        crash |= (abs(x) < 2.4) & (abs(y) < 2.4)
    return (
        (1.0 - crash) * ((a - x) / (a + 6)).clip(0, 1),
        np.stack(obs, 1),
        30 * len(w),
        int(crash.sum()),
    )


def push(seed, w):
    from gym_pusht.envs.pusht import PushTEnv

    env = PushTEnv()
    yy = []
    obs = []
    n = 0
    hits = 0
    for z in w:
        a, _ = env.reset(seed=seed)
        state = []
        reward = 0
        done = False
        for i in range(3):
            state.append(a[:4] / 512.0)
            for k in range(4):
                if done:
                    continue
                u = a[2:4]
                d = 256 - u
                target = (
                    u
                    - d / (np.linalg.norm(d) + 1e-8) * (65 if i == 0 else -30)
                    + 32 * z[i]
                )
                a, reward, done, _, info = env.step(target.clip(0, 512))
                n += 1
        hits += int(done)
        obs.append(state)
        yy.append(reward)
    env.close()
    return np.asarray(yy), np.asarray(obs), n, hits


def data(arg):
    domain, seed, stream, reg = arg
    env = push if domain == "push" else car
    g = np.random.default_rng(seed * 100 + stream)
    if reg is None:
        raw = []
        for j in range(3):
            a = np.empty((2, 2, 2, 2, 3, 2))
            a[..., :j, :] = g.normal(size=(2, 1, 1, 1, j, 2))
            a[..., j, :] = g.normal(size=(2, 2, 2, 1, 2))
            a[..., j + 1 :, :] = g.normal(size=(2, 2, 1, 2, 2 - j, 2))
            raw.append(a.reshape(-1, 3, 2))
        w = np.concatenate(raw)
        y, h, n, r = env(seed, w)
        u = np.stack(
            [
                w[16 * j : 16 * (j + 1), j].reshape(2, 2, 2, 2, 2)[:, :, :, 0]
                for j in range(3)
            ]
        )
        t = y.reshape(3, 2, 2, 2, 2)
        residual = float(abs(t[-1, :, :, :, 0] - t[-1, :, :, :, 1]).max())
        assert residual < 1.0e-12, residual
        coef = (
            (u[:, :, :, 0] - u[:, :, :, 1])
            * (t[:, :, :, 0] - t[:, :, :, 1]).sum(-1)[..., None]
            / 4
        )
        ctx = np.stack([h[16 * j : 16 * (j + 1) : 4, j] for j in range(3)])
        return crossed(t, u), coef.reshape(3, 4, 2), ctx, n, r, len(w), residual
    w = g.normal(size=(4, 3, 2))
    y, h, n, r = env(seed, w)
    all_w = []
    for j in range(3):
        for idx in [0, 1, 2]:
            z = w.copy()
            v = np.roll(h[:, j], 2, 0) if idx == 2 else h[:, j]
            b = np.column_stack([np.ones(4), v]) @ reg[j, min(idx, 1)]
            z[:, j] += (
                np.sqrt(0.1) * b / np.linalg.norm(b, axis=1, keepdims=True).clip(1e-10)
            )
            all_w.extend(z)
    out, _, m, s = env(seed, np.array(all_w))
    return np.r_[y.mean(), out.reshape(9, 4).mean(1)], n + m, r + s, 40


def main(domain):
    start = time.monotonic()
    log = []
    evals = []
    cost = np.zeros(3, int)
    mom = []
    with get_context("fork").Pool(6) as pool:
        for rep in range(3):
            fit = pool.map(data, [(domain, j, rep, None) for j in range(500, 564)])
            cost += np.sum([v[3:6] for v in fit], 0)
            log.append(max(v[-1] for v in fit))
            mom.append(
                {k: np.mean([v[0][k] for v in fit], 0) for k in ["T", "D", "C", "B"]}
            )
            reg = []
            for j in range(3):
                a = np.concatenate([v[2][j] for v in fit])
                y = np.concatenate([v[1][j] for v in fit])
                x = np.column_stack([np.ones(len(a)), a])
                reg.append(
                    [
                        np.vstack([y.mean(0), np.zeros((4, 2))]),
                        np.linalg.solve(x.T @ x + np.eye(5) * 0.1, x.T @ y),
                    ]
                )
            q = pool.map(
                data, [(domain, j, rep, np.array(reg)) for j in range(1000, 1096)]
            )
            cost += np.sum([v[1:] for v in q], 0)
            evals.append(np.stack([v[0] for v in q]))
            print(domain, rep, cost, flush=True)
    y = np.stack(evals)
    diff = y[:, :, 1:] - y[:, :, :1]
    ci_idx = np.random.default_rng(1711).integers(0, 96, (5000, 96))
    dump(
        X / (domain + ".json"),
        dict(
            max_error=log,
            mom=mom,
            base=y[:, :, 0].mean(),
            effects=diff.mean(1),
            ci=np.percentile(diff.mean(0)[ci_idx].mean(1), [2.5, 97.5], axis=0),
            cost=cost,
            elapsed=time.monotonic() - start,
        ),
    )


if __name__ == "__main__":
    main(sys.argv[1])
