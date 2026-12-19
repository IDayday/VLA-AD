"""Compare each frozen direction on true and independently permuted history."""

import torch
from common19 import W, X, put
from cross_ic import trace, gen, random, rank
import numpy as np
from fit_ic import unit
from signal_probe import reflect
from mechanisms import tilt_sample


def runheads(op, pair, ctx, record, first):
    if first:
        op.w = {}
        for source in (X / "weights.npz", X / "others.npz", W / "vweights.npz"):
            op.w.update(dict(np.load(source)))
    R = 12
    a = random(pair, 41910, (R, 6, 8, 3), ctx[0].device)
    b, mu, sd, inputs = trace(op.m, ctx, a)
    x = a.cpu().numpy().reshape(2, R, 6, 24)
    h = mu[:, :, 3].cpu().numpy()
    std = sd.cpu().numpy()
    g = np.stack([np.random.default_rng(119820000 + r["idx"]).random(R) for r in pair])
    o = record["obs"][:, None]
    vo = np.concatenate([o, record["vis"][:, None]], -1)
    static = np.zeros_like(h)
    arms = ["base"]
    mods = [x.copy()]
    stats = [np.zeros((2, R, 4))]
    vec = []
    det = [x[:, :, 0]]
    cos = []
    signs = []

    def add(name, z):
        diff = z - x
        change = (diff[:, :, 0] ** 2).sum(-1) + (
            ((z[:, :, 1:].clip(-1, 1) - x[:, :, 1:].clip(-1, 1)) * std) ** 2
        ).sum((-2, -1))
        stats.append(
            np.stack(
                [
                    0.5 * (diff**2).sum((-2, -1)),
                    (abs(z[:, :, 4]) >= 1).mean(-1),
                    change,
                    (abs(z[:, :, 1:]) >= 1).mean((-2, -1)),
                ],
                -1,
            )
        )
        mods.append(z.astype("f"))
        arms.append(name)

    def direction(k, H):
        wt = op.w[k]
        u = vo if k.startswith("vis") else o
        return wt[0] + u @ wt[1:-24] + H @ wt[-24:]

    for s in range(3):

        def single(name, v, scale=1.0, j=4):
            z = x.copy()
            z[:, :, j] += np.sqrt(0.1) * v * scale
            add(name + str(s), z)

        for t, key in [
            ("T", f"cross_{s}_4_prefix"),
            ("S", f"cross_{s}_4_shuffled"),
            ("VT", f"vis{s}_0"),
            ("VS", f"vis{s}_2"),
        ]:
            v = unit(direction(key, h))
            u = unit(direction(key, np.roll(h, 6, axis=1)))
            cos.append((u * v).sum(-1))
            single(t + "T", v)
            single(t + "S", u)
        key = f"cross_{s}_4_prefix"
        raw = direction(key, h)
        v = unit(raw)
        vec.append(v)
        votes = np.stack([unit(direction(f"cross_{j}_4_prefix", h)) for j in range(3)])
        confidence = np.linalg.norm(votes.mean(0), axis=-1, keepdims=True)
        single("half", v, 0.5)
        single("gate", v, (confidence > 0.65).astype(float))
        single("initial", unit(direction(f"cross_{s}_0_static", static)), j=0)
        allv = np.stack(
            [unit(direction(f"cross_{s}_{j}_static", static)) for j in range(6)], 2
        )
        add("all" + str(s), x + np.sqrt(0.1 / 6) * allv)
        det.append(x[:, :, 0] + np.sqrt(0.1) * unit(direction("z" + str(s), static)))
        signs.append(np.sign((v * x[:, :, 4]).sum(-1)))
        for name, fun, alpha in [
            ("flip", tilt_sample, 0.5),
            ("reflect", reflect, 0.5),
            ("flipzero", tilt_sample, 0.0),
            ("reflectzero", reflect, 0.0),
        ]:
            z = x.copy()
            z[:, :, 4] = fun(x[:, :, 4], v, alpha, g)
            if name == "reflectzero":
                assert np.array_equal(z, x)
            add(name + str(s), z)
    u = torch.as_tensor(np.stack(mods, 2), device=a.device).reshape(2, -1, 6, 8, 3)
    p, lat = op.decode(ctx, u)
    p = p.reshape(2, R, -1, 8, 3)
    error = float((p[:, :, 0] - b).abs().max())
    assert error < 1e-3
    for name in ["reflectzero0", "reflectzero1", "reflectzero2"]:
        assert (p[:, :, arms.index(name)] - p[:, :, 0]).abs().max() < 0.001
    d = gen(
        op.m,
        ctx,
        torch.as_tensor(np.stack(det, 2).astype("f"), device=a.device).reshape(
            2, -1, 8, 3
        ),
    )
    ps = torch.cat([p, d.reshape(2, R, 4, 8, 3)], 2)
    arms += ["D0", "det0", "det1", "det2"]
    if first and rank == 0:
        put(op.out / "arms.json", arms)
    return dict(
        p=ps.flatten(1, 2).cpu().numpy(),
        latency=lat,
        raw=x,
        clip=x[:, :, 1:].clip(-1, 1),
        std=std,
        prefix=h,
        dir=np.stack(vec, 2),
        stats=np.stack(stats, 2),
        cos=np.stack(cos, 2),
        sign=np.stack(signs, 2),
        error=np.full(2, error),
    )
