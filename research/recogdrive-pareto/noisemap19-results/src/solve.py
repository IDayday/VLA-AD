"""P2.2. FP32 paired gradients, 40 full paths per start for all solvers."""

from device import *
import math


def loss(p, t):
    v = p - t
    return (v[..., :2].square().sum(-1) + 4 * v[..., 2].square() + 0.01).sqrt().mean(-1)


def norm(z):
    return z.flatten(-2).norm(dim=-1, keepdim=True)[..., None]


def optimize(a, steps, grad, radius):
    x = a.clone()
    avg = sq = 0.0
    for j in range(steps):
        g = grad(x, j)
        avg = 0.9 * avg + 0.1 * g
        sq = 0.99 * sq + 0.01 * g.square()
        lr = 0.008 + 0.172 * (0.5 + 0.5 * math.cos(math.pi * j / steps))
        x = x - lr * (avg / (1 - 0.9 ** (j + 1))) / (
            (sq / (1 - 0.99 ** (j + 1))).sqrt() + 1.0e-8
        )
        x = x * (radius / norm(x).clamp_min(1e-12)).clamp_max(1)
    assert torch.isfinite(x).all()
    return x


class Solver:
    def __init__(self, m, data, out, opt):
        self.m, self.data, self.out = m, data, out
        self.radius = float(
            np.percentile(
                np.linalg.norm(
                    np.random.default_rng(22107).standard_normal((100000, 24)), axis=1
                ),
                95,
            )
        )

        def f(a, b, c, d, x, t, e, det):
            with torch.enable_grad():
                z = x.detach().requires_grad_(True)
                p = gen(m, (a, b, c, d), z, None if det else e)
                return (torch.autograd.grad(loss(p, t).sum(), z)[0],)

        self.d = Graph(lambda *args: f(*args, True))
        self.n = Graph(lambda *args: f(*args, False))
        self.multi = Graph(lambda *args: f(*args, False))
        self.fs = f

    def __call__(self, ids, pair, h, state, ctx, first):
        with k.share(self.m):
            return self.solve(ids, pair, ctx, first)

    def solve(self, ids, pair, ctx, first):
        m = self.m
        draw = lambda key, *dims: random(pair, key, (*dims, 8, 3), dev)
        truth = torch.as_tensor(self.data["t"][ids], device=dev)
        fix = draw(22101, 5, 5)
        held = draw(22105, 1)
        pos = gen(m, ctx, held, fix[:, 4:5])
        all_t = torch.cat([truth, pos], 1)
        # [B, norm policy, solver, start, target, 8,3]
        x0 = draw(22100, 2, 5)[:, None, None].expand(-1, 2, 5, -1, -1, -1, -1)
        radius = x0.new_tensor([1e8, self.radius])[
            None, :, None, None, None, None, None
        ]
        x0 = x0 * (radius / norm(x0).clamp_min(1e-12)).clamp_max(1)
        es = draw(22102, 40, 5, 5)
        expand = lambda x, n: (
            x[:, None, None, None].expand(-1, 2, n, 2, *x.shape[1:]).flatten(1, 4)
        )
        t = expand(all_t, 1)
        z0 = x0[:, :, 0].flatten(1, 3)
        if first:
            info = {"p95": self.radius, "finite_diff": []}
            for det, op in [(True, self.d), (False, self.n)]:
                z = z0 if det else z0.repeat(1, 3, 1, 1)
                tgt = t if det else t.repeat(1, 3, 1, 1)
                e = expand(fix, 1 if det else 3)
                args = (*ctx, z, tgt, e)
                (g,) = op(*args)
                (check,) = self.fs(*args, det)
                err = float((g - check).norm() / check.norm().clamp_min(1e-8))
                assert err < 1e-4 and torch.equal(g, op(*args)[0])
                d = g / norm(g).clamp_min(1e-8)

                def fn(x):
                    return loss(gen(m, ctx, x, None if det else e), tgt)

                fd = (fn(z + 0.01 * d) - fn(z - 0.01 * d)) / 0.02
                rel = float(
                    (fd - norm(g).squeeze(-1).squeeze(-1)).abs().sum()
                    / g.flatten(-2).norm(dim=-1).sum()
                )
                info["finite_diff"].append([err, rel])
                assert rel < 0.15, rel
            put(self.out / f"gradient{rank:02d}.json", info)

        def grad(x, j):
            (d,) = self.d(*ctx, x[:, :, 0].flatten(1, 3), t, expand(fix, 1))
            e = torch.stack([torch.zeros_like(fix), fix, es[:, j]], 1)
            e = e[:, None, :, None].expand(-1, 2, -1, 2, -1, -1, -1, -1).flatten(1, 4)
            (n,) = self.n(*ctx, x[:, :, 1:].flatten(1, 4), expand(all_t, 3), e)
            return torch.cat([d.reshape_as(x[:, :, :1]), n.reshape_as(x[:, :, 1:])], 2)

        def grad4(x, j):
            e = es[:, 4 * j : 4 * j + 4].transpose(1, 2)
            v = x.flatten(1, 4).repeat_interleave(4, 1)
            (g,) = self.multi(
                *ctx, v, t.repeat_interleave(4, 1), expand(e, 1).flatten(1, 2)
            )
            return g.reshape(*x.shape[:-2], 4, 8, 3).mean(-3)

        x = torch.cat(
            [
                optimize(x0[:, :, :4], 40, grad, radius),
                optimize(x0[:, :, 4:], 10, grad4, radius),
            ],
            2,
        )
        assert float(norm(x[:, 1]).max()) <= self.radius + 1e-4
        z = x.flatten(1, 4)
        a = gen(m, ctx, z)
        b = gen(m, ctx, z, torch.zeros_like(expand(fix, 5)))
        same = gen(m, ctx, z, expand(fix, 5))

        def sample(key, n):
            e = draw(key, 5, n, 5)
            v = z.repeat_interleave(n, dim=1)
            eps = expand(e, 5).flatten(1, 2)
            return torch.cat(
                [gen(m, ctx, q, u) for q, u in zip(v.split(100, 1), eps.split(100, 1))],
                1,
            ).reshape(2, 100, n, 8, 3)

        valid = sample(22103, 4)
        which = (
            loss(valid, expand(all_t, 5)[:, :, None])
            .mean(2)
            .reshape(2, 2, 5, 2, 5)
            .argmin(3)
        )
        blind = sample(22104, 16)
        result = torch.cat((a, b, same, blind.flatten(1, 2)), 1)
        return dict(
            p=result.cpu().numpy(),
            target=all_t.cpu().numpy(),
            choose=which.cpu().numpy(),
            z=x.cpu().numpy(),
            initial=x0[:, 0, 0].cpu().numpy(),
            clip=(es.abs() >= 1).float().flatten(1).mean(1).cpu().numpy(),
        )


if __name__ == "__main__":
    tag = sys.argv[1]
    driver(
        Solver, root / "P2/P2.2" / tag, tag == "extra", None if tag == "extra" else 32
    )
