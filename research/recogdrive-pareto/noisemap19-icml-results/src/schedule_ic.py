"""Exploratory two-period gains on frozen explicit heads. Common random streams."""

from grid_ic import *


def decoder(m, ctx, z, e, u, r):
    x = z.expand(-1, 192, -1, -1).flatten(0, 1)
    for j in range(5):
        ts = m.ddim_t[j].expand(len(x)).contiguous()
        add = m.ddim_sqrt_one_minus_alphas[j] * u * r[int(j >= 3)]

        def hook(module, args):
            return args[0] + add.flatten(0, 1), args[1]

        h = m.action_encoder.register_forward_pre_hook(hook)
        try:
            mu, lv = k.call(m, ctx, x, ts, ts.new_full(ts.shape, j), False)
        finally:
            h.remove()
        sd = (lv * 0.5).exp().clamp_min(m.eval_min_sampling_denoising_std)
        x = mu + sd * e[:, :, j].expand(-1, 192, -1, -1).flatten(0, 1).clamp(-1, 1)
    return m.denorm_odo(x.clamp(-1, 1)).reshape_as(u)


class Schedule(Grid):
    def __init__(self, m, data, out, opt):
        super().__init__(m, data, out, opt)
        mat = [[i / 4, j / 4] for i in (1, 2, 3, 4) for j in (1, 2, 3, 4)]
        self.gains = (
            torch.tensor(mat, device=dev, dtype=torch.float32)
            .T.repeat_interleave(12, dim=1)[:, None, :, None, None]
            .contiguous()
        )
        self.graph = Graph(
            lambda a, b, c, d, z, e, u, r: (decoder(m, (a, b, c, d), z, e, u, r),)
        )

    def __call__(self, ids, pair, h, state, ctx, first):
        feat = code(torch.tensor(self.data["t"][ids], device=dev), state)
        raw = torch.stack([a(feat) for a in self.heads], 1)
        u = 2 * torch.tanh(raw * 0.5).reshape(2, 12, 8, 3).repeat(1, 16, 1, 1)
        qs = []
        lat = []
        with k.share(self.m):
            for j in range(4):
                z, e = draws(pair, 51 + j)
                torch.cuda.synchronize()
                t = time.perf_counter()
                q = self.graph(*ctx, z, e, u, self.gains)[0]
                torch.cuda.synchronize()
                lat.append(time.perf_counter() - t)
                if first and not j:
                    other = decode(self.m, ctx, z, e, u * self.gains[0], self.r)
                    diag = [
                        *range(0, 12),
                        *range(60, 72),
                        *range(120, 132),
                        *range(180, 192),
                    ]
                    assert float((other[:, diag] - q[:, diag]).abs().max()) < 0.001
                qs.append(q)
        return dict(p=torch.cat(qs, 1).cpu().numpy(), latency=np.tile(lat, (2, 1)))


if __name__ == "__main__":
    tag = sys.argv[1]
    part = "cal" if tag in ("tiny", "check") else tag
    sel = None if part == "extra" else split()[part][: dict(tiny=2, check=32).get(tag)]
    driver(Schedule, X / "schedule" / tag, part == "extra", selection=sel, options=part)
