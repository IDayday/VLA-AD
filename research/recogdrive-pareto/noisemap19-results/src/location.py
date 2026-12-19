"""P2.3 no retraining. Held out seeds, native, matched directional probes and semantic swaps."""

from device import *


def norm(x):
    return x.flatten(-2).norm(dim=-1)[..., None, None]


def unit(x):
    return x / norm(x).clamp_min(1e-12)


def trace(m, ctx, z, e, offset=None):
    x = z if offset is None else z + offset[:, :, 0]
    states = [x]
    dw = []
    for j in range(5):
        t = m.ddim_t[j].expand(z.shape[0] * z.shape[1]).contiguous()
        mu, lv = k.call(m, ctx, x.flatten(0, 1), t, t.new_full(t.shape, j), False)
        step = (lv * 0.5).exp().clamp_min(m.eval_min_sampling_denoising_std) * e[
            :, :, j
        ].flatten(0, 1).clamp(-m.eval_randn_clip_value, m.eval_randn_clip_value)
        dw.append(step.reshape_as(x))
        x = (mu + step).reshape_as(x)
        if offset is not None:
            x = x + offset[:, :, j + 1]
        states.append(x)
    return m.denorm_odo(x.clamp(-1, 1)), states, torch.stack(dw, 2)


class Location:
    def __init__(self, m, data, out, opt):
        self.m, self.data, self.out = m, data, out
        # Always use the resampled NS arm, unconstrained, start chosen by validation only.
        files = sorted((root / "P2/P2.2" / opt).glob("*.npz"))
        self.z = {}
        for f in files:
            with np.load(f) as d:
                choice = d["choose"][:, 0, 3, :4]
                for i, idx in enumerate(d["idx"]):
                    self.z[idx] = d["z"][i, 0, 3, choice[i], np.arange(4)]

        def evaluate(a, b, c, d, z, e, u):
            y, x, dw = trace(m, (a, b, c, d), z, e, u)
            return y, dw

        self.ev = Graph(evaluate)

    def __call__(self, ids, pair, h, state, ctx, first):
        draw = lambda seed, *shape: random(pair, seed, (*shape, 8, 3), dev)
        m = self.m
        z = torch.stack(
            [
                draw(23200, 1).expand(-1, 4, -1, -1),
                torch.as_tensor(self.data["z"][ids], device=dev),
                torch.as_tensor(np.stack([self.z[r["idx"]] for r in pair]), device=dev),
            ],
            1,
        ).flatten(1, 2)
        expand = lambda q: q[:, None].expand(-1, 12, -1, -1, -1, -1)
        e = expand(draw(23201, 16, 5))
        other = expand(draw(23202, 16, 5))
        dz = draw(23203, 16)[:, None].expand(-1, 12, -1, -1, -1)
        raw = z[:, :, None].expand_as(dz)
        with k.share(m):
            ps = []
            ds = []

            def call(x, w, off=None):
                y, step = self.ev(
                    *ctx,
                    x.flatten(1, 2),
                    w.flatten(1, 2),
                    torch.zeros((2, 192, 6, 8, 3), device=dev) if off is None else off,
                )
                ps.append(y)
                return step

            old = call(raw, e)
            if first:
                assert (
                    float(
                        (ps[-1] - gen(m, ctx, raw.flatten(1, 2), e.flatten(1, 2)))
                        .abs()
                        .max()
                    )
                    < 0.001
                )
            for alt in [dz, unit(dz) * norm(raw)]:
                call(alt, e)
                ds.append(norm(alt - raw).reshape(2, 12, 16))
            for j in range(5):
                w = e.clone()
                w[:, :, :, j] = other[:, :, :, j]
                assert torch.equal(w[:, :, :, :j], e[:, :, :, :j]) and torch.equal(
                    w[:, :, :, j + 1 :], e[:, :, :, j + 1 :]
                )
                step = call(raw, w)
                ds.append(norm(step[:, :, j] - old[:, :, j]).reshape(2, 12, 16))
            with torch.enable_grad():
                y, states, _ = trace(
                    m, ctx, z.detach().requires_grad_(True), e[:, :, 0]
                )
                a = y[:, :, -1, 2].detach()
                f = (y[:, :, -1, 0] * a.cos() + y[:, :, -1, 1] * a.sin()).sum()
                grad = torch.stack(torch.autograd.grad(f, states), 2)
            assert torch.isfinite(grad).all()
            # For local probes use the first suffix only. Hold the direction fixed across locations.
            rand = unit(draw(23204, 1)).expand(-1, 12, -1, -1)
            inputs = []
            eps = []
            offset = []
            sizes = []
            for method in range(3):
                for j in range(6):
                    v = unit(grad[:, :, j]) if method == 1 else rand
                    for sign in [1, -1]:
                        w = e[:, :, 0].clone()
                        u = z.new_zeros((2, 12, 6, 8, 3))
                        zi = z
                        v0 = v * sign * 0.25
                        if method < 2:
                            u[:, :, j] = v0
                        elif j == 0:
                            zi = z + v0
                        else:
                            w[:, :, j - 1] += v0
                        inputs.append(zi)
                        eps.append(w)
                        offset.append(u)
            local, _, step = trace(
                m, ctx, torch.cat(inputs, 1), torch.cat(eps, 1), torch.cat(offset, 1)
            )
            y0, _, dw0 = trace(m, ctx, z, e[:, :, 0])
            for ix, v in enumerate(offset):
                j = (ix // 2) % 6
                size = (
                    v[:, :, j]
                    if ix < 24
                    else (
                        inputs[ix] - z
                        if not j
                        else (
                            step[:, ix * 12 : (ix + 1) * 12, j - 1] - dw0[:, :, j - 1]
                        )
                    )
                )
                sizes.append(norm(size).reshape(2, 12))
            p = torch.cat(ps + [y0, local], 1)
            return dict(
                p=p.cpu().numpy(),
                native_size=torch.stack(ds, 1).cpu().numpy(),
                local_size=torch.stack(sizes, 1).cpu().numpy(),
                gradient=norm(grad).reshape(2, 12, 6).cpu().numpy(),
                sat=(e.abs() >= 1).float().mean((1, 2, 4, 5)).cpu().numpy(),
            )


if __name__ == "__main__":
    tag = sys.argv[1]
    driver(
        Location,
        root / "P2/P2.3" / tag,
        tag == "extra",
        None if tag == "extra" else 32,
        options=tag,
    )
