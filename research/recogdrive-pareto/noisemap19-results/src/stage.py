"""P2.3 single positions. Fit valid targets only. Also measure a scene-shuffled command control."""

import adapt
from adapt import *
from design import split

out = root / "P2/P2.3/learn"
channels = ["init", "step1", "step2", "step3", "step4", "step5", "shared", "explicit"]


def keys(tag):
    return [(c, "valid", seed) for c in channels for seed in (191, 192, 193)]


def routes(ch):
    return torch.tensor(
        [[int(c == t) for t in channels] for c in ch], device=dev, dtype=torch.float32
    ).T.contiguous()[:, :, None, None]


def decode(m, ctx, z, e, u, r, stats=False):
    x = (z + u * r[0]).flatten(0, 1)
    stats1 = [(u * r[0]).square().mean((-1, -2))]
    for j in range(5):
        ts = m.ddim_t[j].expand(len(x)).contiguous()
        add = m.ddim_sqrt_one_minus_alphas[j] * u * r[7]

        def hook(mod, args):
            return args[0] + add.flatten(0, 1), args[1]

        handle = m.action_encoder.register_forward_pre_hook(hook)
        try:
            mu, lv = k.call(m, ctx, x, ts, torch.full_like(ts, j), False)
        finally:
            handle.remove()
        sd = (lv * 0.5).exp().clamp_min(m.eval_min_sampling_denoising_std)
        b = m.eval_randn_clip_value
        a = e[:, :, j]
        noise = (a + u * (r[j + 1] + r[6])).clamp(-b, b)
        x = mu + sd * noise.flatten(0, 1)
        if stats:
            change = (noise - a.clamp(-b, b)).flatten(0, 1) * sd
            stats1.append((change.reshape_as(u) + add).square().mean((-1, -2)))
    p = m.denorm_odo(x.clamp(-1, 1)).reshape_as(u)
    if stats:
        return p, torch.stack(stats1, -1)
    return p


class Stage:
    def __init__(self, m, data, directory, opt):
        self.data = data
        mods = nn.ModuleList([head(s) for c, l, s in keys("stage")])
        p = out / "stage/frozen.pt"
        assert sha(p) == get(out / "stage/fit.json")["head_sha256"]
        mods.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
        self.mods = mods.to(dev).eval().requires_grad_(False)
        self.m = m
        self.graph = Graph(
            lambda a, b, c, d, z, e, u, r: decode(m, (a, b, c, d), z, e, u, r, True)
        )
        self.part = opt
        self.r = routes(
            ["init"] * 4 + [c for c, l, s in keys("stage") for _ in range(4)]
        )
        self.gains = [1.0] if opt != "cal" else [1.0, 0.5, 0.25, 0.125]

    def __call__(self, ids, pair, h, state, ctx, first):
        t = torch.as_tensor(self.data["t"][ids], device=dev)
        feat = code(t, state)
        shuffled = torch.cat((feat[:, :, :20], feat.flip(0)[:, :, 20:]), -1)
        pp = []
        ss = []

        def project(c):
            x = 2 * torch.tanh(
                torch.cat([f(c) for f in self.mods], 1).reshape(2, -1, 8, 3) * 0.5
            )
            return torch.cat((x[:, :4] * 0, x), 1)

        u = project(feat)
        neg = project(shuffled)
        with k.share(self.m):
            for j in range(4 if self.part in ["cal", "smoke"] else 16):
                z, e = draws(pair, 4031 + j)
                for gain in self.gains:
                    q, b = self.graph(*ctx, z, e, u * gain, self.r)
                    pp.append(q)
                    ss.append(b)
                if j < 4:
                    q, b = self.graph(*ctx, z, e, neg, self.r)
                    pp.append(q)
                    ss.append(b)
        return dict(
            p=torch.cat(pp, 1).cpu().numpy(),
            energy=torch.stack(ss, 1).cpu().numpy(),
            different=np.full(2, ids[0] != ids[1]),
        )


if __name__ == "__main__":
    part = sys.argv[1]
    if part == "train":
        adapt.config = keys
        adapt.route = routes
        adapt.decode = decode
        adapt.out3 = out
        adapt.train("stage")
    else:
        ix = split()
        sel = (
            None
            if part == "extra"
            else (ix["cal"][:32] if part == "smoke" else ix[part])
        )
        driver(Stage, out / part, part == "extra", selection=sel, options=part)
