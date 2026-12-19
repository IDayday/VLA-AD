"""Paired raw independent Gaussians. Full recomputation, no cached prefixes."""

from split_ic import X
import device
from device import *
from factor import native

from rect_ic import arrays


def trace(m, ctx, a):
    x = a[:, :, 0].flatten(0, 1)
    mu = []
    s = []
    states = []
    for j in range(5):
        states.append(x)
        ts = m.ddim_t[j].expand(len(x)).contiguous()
        y, lv = k.call(m, ctx, x, ts, ts.new_full(ts.shape, j), False)
        sd = (0.5 * lv).exp().clamp_min(m.eval_min_sampling_denoising_std)
        x = y + sd * a[:, :, j + 1].flatten(0, 1).clamp(-1, 1)
        mu.append(y)
        s.append(sd.expand_as(y))
    return (
        m.denorm_odo(x.clamp(-1, 1)).reshape_as(a[:, :, 0]),
        *[torch.stack(t, 1).reshape(2, -1, 5, 24) for t in [mu, s, states]],
    )


class Cross:
    def __init__(self, m, data, out, opt):
        self.m = m
        self.tag = opt
        assert (
            m.eval_randn_clip_value == 1 and m.eval_min_sampling_denoising_std == 0.0001
        )
        self.graph = Graph(lambda a, b, c, d, u: trace(m, (a, b, c, d), u))

    def __call__(self, ids, pair, h, state, ctx, first):
        tag = self.tag
        obs = torch.cat(
            (state.status_feature.reshape(2, 8), state.his_traj.reshape(2, 12)), 1
        )
        rec = dict(obs=obs.cpu().numpy())
        l = []
        v = []
        err = []
        m = self.m
        jobs = (
            [("cross", 31100)]
            if tag not in ("cal", "fit")
            else [("cross", 31110 + i) for i in range(3)]
            + [("plain", 31120 + i) for i in range(3)]
        )
        for name, key in jobs:
            a = torch.from_numpy(np.stack([arrays(r, name, key) for r in pair])).to(dev)
            if first and len(v) == 0:
                tests, _ = native(m, h, state, ctx, a[:, :1, 0], a[:, :1, 1:])
                assert tests["Nget_action"] < 0.001
                rec["native"] = np.full(2, tests["Nget_action"])
            with k.share(m):
                torch.cuda.synchronize()
                st = time.perf_counter()
                p, mu, sd, x = self.graph(*ctx, a)
                torch.cuda.synchronize()
                l.append(time.perf_counter() - st)
                check = (
                    first
                    or ids[0] // world < 4
                    or any((r["idx"] * 271) % 100 == 0 for r in pair)
                )
                delta = -1.0
                if check:
                    exact = gen(m, ctx, a[:, :, 0], a[:, :, 1:])
                    delta = float((exact - p).abs().max())
                    assert delta < 0.001, delta
                err.append(delta)
            if name == "cross":
                y = p.reshape(2, 6, 2, 2, 2, 2, 8, 3)
                assert torch.equal(y[:, 5, :, :, :, 0], y[:, 5, :, :, :, 1])
            v.append((p, mu))
            if tag not in ("fit", "cal"):
                rec.update(
                    raw=a.cpu().numpy(),
                    clip=a[:, :, 1:].clamp(-1, 1).cpu().numpy(),
                    sd=sd.cpu().numpy(),
                    inputs=x.cpu().numpy(),
                )
        if "native" not in rec:
            rec["native"] = np.full(2, -1.0)
        rec.update(
            p=torch.cat([p for p, m in v], 1).cpu().numpy(),
            mu=torch.cat([m for p, m in v], 1).cpu().numpy(),
            latency=np.tile(l, (2, 1)),
            error=np.tile(err, (2, 1)),
        )
        return rec


def runset(cls, task, tag, part):
    rr = get(X / "samples.json")[part]
    device.rows = lambda extra: rr
    device.cache = lambda extra: {}
    driver(cls, X / task / tag, limit=dict(tiny=2, check=32).get(tag), options=tag)


if __name__ == "__main__":
    tag = sys.argv[1]
    runset(Cross, "cross", tag, tag if tag in ("fit", "cal") else "pilot")
