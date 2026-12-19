"""Consistently deterministic initial steering and perturbed output baselines."""

from cross_ic import *


class Baselines:
    def __init__(self, m, data, out, opt):
        self.m = m
        self.d = Graph(lambda a, b, c, d, z: (gen(m, (a, b, c, d), z),))
        self.n = Graph(lambda a, b, c, d, z, e: (gen(m, (a, b, c, d), z, e),))

    def __call__(self, ids, pair, h, state, ctx, first):
        q = []
        u = []
        v = []
        with k.share(self.m):
            for seed in range(3):
                z = random(pair, 32100 + seed, (96, 8, 3), dev)
                e = random(pair, 32130 + seed, (1, 5, 8, 3), dev)
                w = random(pair, 32160 + seed, (96, 8, 3), dev)
                pd = self.d(*ctx, z)[0]
                pn = self.n(*ctx, z[:, :1], e)[0]
                u.append(z)
                v.append(w)
                q.extend([pd, pn + w * w.new_tensor([0.05, 0.05, 0.005])])
        return dict(
            p=torch.cat(q, 1).cpu().numpy(),
            z=torch.stack(u, 1).cpu().numpy(),
            w=torch.stack(v, 1).cpu().numpy(),
        )


if __name__ == "__main__":
    runset(Baselines, "other", "fit", "fit")
