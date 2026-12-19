"""Finite-budget numerical inversion through the original deterministic DDIM. No optimization of model parameters."""

import torch, numpy as np, os, math
import kernel as k


class Inverse:
    def __init__(self, m, dev, gen, Graph, random):
        self.m = m
        self.dev = dev
        self.random = random
        self.gen = gen
        self.steps = 40

        def cost(x, y):
            # Smooth position error plus yaw on a 2 m lever arm
            d = x - y
            return (
                (d[..., :2].square().sum(-1) + 4 * d[..., 2].square() + 0.01).sqrt()
            ).mean(-1)

        self.cost = cost

        def grad(a, b, c, d, z, t):
            with torch.enable_grad():
                var = z.detach().requires_grad_(True)
                y = gen(m, (a, b, c, d), var)
                loss = cost(y, t)
                g = torch.autograd.grad(loss.sum(), var)[0]
                return loss.detach(), g

        self.grad = Graph(grad)

        def sens(a, b, c, d, z):
            with torch.enable_grad():
                var = z.detach().requires_grad_(True)
                y = gen(m, (a, b, c, d), var)
                yaw = y[:, :, -1, 2].detach()
                end = (y[:, :, -1, 0] * yaw.cos() + y[:, :, -1, 1] * yaw.sin()).sum()
                return y.detach(), torch.autograd.grad(end, var)[0]

        self.sens = Graph(sens)
        self.sample = Graph(
            lambda a, b, c, d, z, e: (
                gen(m, (a, b, c, d), z),
                gen(m, (a, b, c, d), z[:, :4], e),
            )
        )
        self.prior = Graph(lambda a, b, c, d, z: (gen(m, (a, b, c, d), z),))

    @torch.no_grad()
    def __call__(self, rows, h, a, first):
        with k.share(self.m):
            return self.apply(rows, k.context(self.m, h, a), first)

    def apply(self, rows, ctx, first):
        draw = lambda seed, shape: self.random(rows, seed, shape, self.dev)
        z = draw(19, (64, 8, 3))
        held = draw(21, (1, 8, 3))
        (plans,) = self.prior(*ctx, torch.cat((z, held), 1))
        # Held-out positive control. No access to its generating noise during optimization.
        target = torch.cat(
            [
                torch.tensor(
                    [r["target"] for r in rows], device=self.dev, dtype=torch.float32
                ),
                plans[:, -1:],
            ],
            1,
        )
        near = self.cost(plans[:, None, :64], target[:, :, None]).argmin(2)
        warm = z[torch.arange(len(rows), device=self.dev)[:, None], near]
        x = torch.cat((warm, draw(22, (5, 8, 3))), 1)
        t = target.repeat(1, 2, 1, 1)
        best = x.clone()
        val = torch.full(x.shape[:2], float("inf"), device=self.dev)
        trace = []
        v = 0.0
        u = 0.0
        for i in range(self.steps + 1):
            f, g = self.grad(*ctx, x, t)
            if first and i == 0:
                test = self.grad.f(*ctx, x, t)
                delta = float((test[1] - g).norm() / test[1].norm().clamp_min(1.0e-9))
                assert delta < 1.0e-4, delta
                print("gradient check", delta, flush=True)
            best = torch.where((f < val)[:, :, None, None], x, best)
            val = torch.minimum(val, f)
            if i in (0, 5, 10, 20, 40):
                trace.append(val)
            u = 0.9 * u + 0.1 * g
            v = 0.99 * v + 0.01 * g.square()
            rate = 0.008 + 0.172 * (0.5 + 0.5 * math.cos(math.pi * i / self.steps))
            x = x - rate * (u / (1 - 0.9 ** (i + 1))) / (
                (v / (1 - 0.99 ** (i + 1))).sqrt() + 1.0e-8
            )
        choose = val[:, 5:] < val[:, :5]
        opt = torch.where(choose[:, :, None, None], best[:, 5:], best[:, :5])
        center, sens = self.sens(*ctx, opt)
        # Same 4 random unoriented directions at every radius plus the local endpoint gradient.
        unit = lambda v: (
            v / v.flatten(-2).norm(dim=-1).clamp_min(1.0e-12)[..., None, None]
        )
        direc = torch.cat(
            (unit(draw(23, (4, 4, 8, 3))), unit(sens[:, :4])[:, :, None]), 2
        )
        rad = opt.new_tensor([0.05, 0.25, 1.0, 2.0])
        moves = torch.stack((direc, -direc), 3).flatten(2, 3)
        cloud = (
            opt[:, :4, None, None]
            + moves[:, :, None] * rad[None, None, :, None, None, None]
        )
        query = torch.cat((opt, cloud.flatten(1, 3)), 1)
        pred, stoch = self.sample(*ctx, query, draw(24, (4, 5, 8, 3)))
        delta = (pred[:, :5] - center).abs().flatten(2).amax(-1)
        assert torch.isfinite(delta).all()
        assert torch.isfinite(opt).all() and torch.isfinite(val).all()
        out = dict(
            p=torch.cat((pred, stoch), 1),
            z=opt,
            near=near,
            trace=torch.stack(trace, 1),
            target=target,
            center=center,
            delta=delta,
            choose=choose,
            sens=sens,
            dirs=direc,
            known=held,
        )
        return {name: v.cpu().numpy() for name, v in out.items()}
