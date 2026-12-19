"""Transfer deterministic inverses to the native sampler, with fixed paired suffix draws."""

import kernel as k
import torch, numpy as np, os


class Transfer:
    def __init__(self, m, dev, gen, Graph, random):
        self.m = m
        self.dev = dev
        self.random = random
        d = (
            k.R
            / "noisemap19"
            / "inv2"
            / os.environ["ARM19"]
            / ("%02d.npz" % int(os.environ["LOCAL_RANK"]))
        )
        with np.load(d) as q:
            self.anchors = {int(j): a[:4] for j, a in zip(q["idx"], q["z"])}
        self.graph = Graph(lambda a, b, c, d, z, e: (gen(m, (a, b, c, d), z, e),))

    @torch.no_grad()
    def __call__(self, rows, h, a, first):
        draw = lambda seed, shape: self.random(rows, seed, shape, self.dev)
        opt = torch.tensor(
            np.stack([self.anchors[r["idx"]] for r in rows]), device=self.dev
        )
        z = draw(19, (64, 8, 3))
        e = draw(20, (32, 5, 8, 3))
        zz = [z[:, :16], opt.repeat_interleave(16, 1), z[:, 16:24]]
        ee = [e[:, :16], e[:, :16].repeat(1, 4, 1, 1, 1), e[:, :8]]
        for j in range(5):
            v = e[:, :8].clone()
            v[:, :, j] = e[:, 16:24, j]
            zz.append(z[:, :8])
            ee.append(v)
        with k.share(self.m):
            (p,) = self.graph(
                *k.context(self.m, h, a), torch.cat(zz, 1), torch.cat(ee, 1)
            )
        return dict(p=p.cpu().numpy(), z=opt.cpu().numpy())
