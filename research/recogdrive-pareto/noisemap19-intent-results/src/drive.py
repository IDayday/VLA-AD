"""Fresh frozen NS traces. Frame seeds index raw Gaussians independently of method."""

from cross_ic import *
from common19 import samples, W
from pathlib import Path
import sys


class Run:
    def __init__(self, m, data, out, tag):
        self.m = m
        self.tag = tag
        self.out = out
        self.graph = Graph(
            lambda a, b, c, d, z: (gen(m, (a, b, c, d), z[:, :, 0], z[:, :, 1:]),)
        )

    def decode(self, ctx, x):
        y = []
        lat = []
        for a in x.split(96, 1):
            shape = a.size(1)
            if shape < 96:
                a = torch.cat([a, a[:, :1].expand(-1, 96 - shape, -1, -1, -1)], 1)
            torch.cuda.synchronize()
            st = time.monotonic()
            y.append(self.graph(*ctx, a.contiguous())[0][:, :shape])
            torch.cuda.synchronize()
            lat.append(time.monotonic() - st)
        return torch.cat(y, 1), np.tile(lat, (2, 1))

    def __call__(self, ids, pair, h, state, ctx, first):
        obs = torch.cat(
            [state.status_feature.reshape(2, 8), state.his_traj.reshape(2, 12)], 1
        )
        vis = h.mean(1).reshape(2, 24, 64).mean(-1)
        if first and rank == 0:
            print("inputs", h.shape, obs.shape)
        record = dict(obs=obs.cpu().numpy(), vis=vis.cpu().numpy())
        with k.share(self.m):
            if self.tag in ["tiny", "check", "prior", "visual", "a_base"]:
                seed = {"visual": 41003, "a_base": 41004}.get(self.tag, 41001)
                n = 80 if seed == 41001 else 16
                a = random(pair, seed, (n, 6, 8, 3), dev)
                p, lat = self.decode(ctx, a)
                delta = float(
                    (gen(self.m, ctx, a[:, :1, 0], a[:, :1, 1:]) - p[:, :1]).abs().max()
                )
                assert delta < 0.001, delta
                if first:
                    q, _ = native(self.m, h, state, ctx, a[:, :1, 0], a[:, :1, 1:])
                    assert q["Nget_action"] < 0.001
                if seed == 41001:
                    d = gen(self.m, ctx, random(pair, 41002, (16, 8, 3), dev))
                    p = torch.cat((p, d), 1)
                record.update(p=p.cpu().numpy(), latency=lat, error=np.full(2, delta))
            else:
                from intervene import extra

                record.update(extra(self, pair, ctx, record, first))
        return record


if __name__ == "__main__":
    tag = sys.argv[1]
    part = dict(
        visual="fit",
        tiny="pilot",
        check="pilot",
        dictionary="fit",
        reference="cal",
        retest="eval",
        assessment="eval",
        pilotpairs="pilot",
    ).get(tag, "eval")
    if tag == "a_base":
        rr = get(W / "acohort.json")["all"]
    else:
        rr = samples[part]
    device.rows = lambda extra: rr
    device.cache = lambda extra: {}
    driver(Run, W / tag, limit=dict(tiny=2, check=32).get(tag), options=tag)
