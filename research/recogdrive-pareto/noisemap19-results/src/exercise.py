"""Matched request evaluation. One draw per comparison, no selection on outcomes."""

from adapt import *


def grid(tag, part):
    names = config(tag)
    z = [("base", 0)]
    if tag == "tiny":
        gains = [1]
    elif part in ["test", "extra"]:
        return get(out3 / "frozen_plus.json")["settings"]
    else:
        gains = [0.125, 0.25, 0.5, 0.75, 1.0]
    for c, a, _ in names:
        if (c, a, _) != next(x for x in names if x[:2] == (c, a)):
            continue
        for g in gains:
            z.append((c + "_" + a, g))
        if tag == "study" and a == "valid" and part == "cal":
            for g in sorted(
                (set(np.arange(1, 17) / 32) | set(np.arange(9, 17) / 16)) - set(gains)
            ):
                z.append((c + "_" + a, g))
    return z


class Exercise:
    def __init__(self, m, data, out, opt):
        tag, part = opt
        self.m = m
        self.data = data
        self.keys = keys = config(tag)
        self.mods = nn.ModuleList([head(s) for c, l, s in keys])
        path = out3 / tag / "frozen.pt"
        assert sha(path) == get(out3 / tag / "fit.json")["head_sha256"]
        self.mods.load_state_dict(
            torch.load(path, map_location="cpu", weights_only=True)
        )
        self.mods = self.mods.to(dev).eval().requires_grad_(False)
        settings = grid(tag, part)
        self.repeats = 2 if tag in ("tiny", "mini") else 4
        if rank == 0:
            put(out / "settings.json", settings)
        self.indices = [
            (i, g)
            for label, g in settings
            for i, (c, l, s) in enumerate(keys)
            if (label == c + "_" + l or (label == "base" and i == 0))
        ]
        self.gains = torch.tensor(
            [g for i, g in self.indices], device=dev, dtype=torch.float32
        )[None, :, None, None, None]
        self.route = route([keys[i][0] for i, g in self.indices for _ in range(4)])
        self.w = min(192, len(self.indices) * 4)
        self.graph = Graph(
            lambda a, b, c, d, z, e, u, t: decode(m, (a, b, c, d), z, e, u, t, True)
        )

    def __call__(self, ids, pair, h, state, ctx, first):
        feat = code(torch.tensor(self.data["t"][ids], device=dev), state)
        raw = [f(feat) for f in self.mods]
        u = (
            2
            * torch.tanh(
                torch.stack([raw[i] for i, g in self.indices], 1) * 0.5
            ).reshape(2, -1, 4, 8, 3)
            * self.gains
        ).flatten(1, 2)
        w = self.w
        plans = []
        stats = []
        err = 0
        with k.share(self.m):
            for key in range(51, 51 + self.repeats):
                z, e = draws(pair, key)
                pp = []
                stat = []
                for j in range(0, u.shape[1], w):
                    v = u[:, j : j + w]
                    a = self.route[:, j : j + w]
                    n = v.shape[1]
                    if n < w:
                        v = torch.cat((v, u[:, : w - n]), 1)
                        a = torch.cat((a, self.route[:, : w - n]), 1)
                    p, b = self.graph(*ctx, z, e, v, a)
                    pp.append(p[:, :n])
                    stat.append(b[:, :n])
                p = torch.cat(pp, 1)
                plans.append(p)
                stats.append(torch.cat(stat, 1))
                assert (p[:, :4] - p[:, :1]).abs().max() < 0.001
                if first:
                    other = gen(
                        self.m,
                        ctx,
                        z.expand(-1, w, -1, -1),
                        e.expand(-1, w, -1, -1, -1),
                    )
                    err = max(err, float((p[:, :1] - other[:, :1]).abs().max()))
                    assert err < 0.001, err
        return dict(
            p=torch.cat(plans, 1).cpu().numpy(),
            stats=torch.stack(stats, 1).cpu().numpy(),
            feat=feat.cpu().numpy(),
            err=np.full(2, err),
        )


if __name__ == "__main__":
    tag, part = sys.argv[1:3]
    ix = split()
    if tag == "tiny":
        ids = ix["train"][:8]
    elif tag == "mini":
        ids = ix["cal"][:64]
    elif part == "extra":
        ids = None
    else:
        ids = ix[part]
    driver(
        Exercise, out3 / tag / part, part == "extra", selection=ids, options=(tag, part)
    )
