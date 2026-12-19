"""P2.1 paired interventions. Archive width for deterministic fixed z. Eager parity first."""

from device import *

sys.path.insert(0, str(kit))
import pilot


def native(m, h, state, ctx, z, e):
    err = {}
    pairs = []
    for det in (True, False):
        ref = gen(m, ctx, z, None if det else e)[:, 0]

        def original(chain, train=False):
            seq = [t.clone() for t in e[:, 0].unbind(1)]
            with patch.object(torch, "randn_like", side_effect=seq):
                if chain:
                    return m.sample_chain(
                        h,
                        state.his_traj,
                        state.status_feature,
                        z[:, 0].clone(),
                        det,
                        state,
                    )[1]
                return m.get_action(h, state, z[:, 0].clone(), det).pred_traj

        a = original(False)
        b = original(True)
        with (
            patch.object(
                m, "min_sampling_denoising_std", m.eval_min_sampling_denoising_std
            ),
            patch.object(m, "randn_clip_value", m.eval_randn_clip_value),
        ):
            aligned = original(True)
        key = "D" if det else "N"
        for tag, p in [
            ("get_action", a),
            ("sample_chain", b),
            ("matched_chain", aligned),
        ]:
            err[key + tag] = float((p - ref).abs().max())
            if tag != "sample_chain" or det:
                assert err[key + tag] < 0.001, err
        pairs.extend([ref, a, b, aligned])
    return err, torch.stack(pairs, 1)


class Factor:
    def __init__(self, m, data, out, opt):
        self.m, self.data, self.out = m, data, out
        pilot.SEEDS.update(suffix=19132, fixed=19133, matched=19134, redraw=19135)
        self.graph = {
            a: Graph(
                lambda h, b, c, d, z, e, a=a: (
                    generate(m, (h, b, c, d), z, e, a, k.call),
                )
            )
            for a in ARMS
        }

    def __call__(self, ids, pair, h, state, ctx, first):
        m = self.m
        anchor = self.data["z"][ids]
        z, e = pilot.inputs(run, pair, anchor, 16, dev)
        assert z["inverse"].shape == (2, 64, 8, 3)
        norm = lambda a: a.flatten(-2).norm(dim=-1)
        assert (norm(z["inverse"]) - norm(z["matched"])).abs().max() < 1.0e-5
        if first:
            err, control = native(m, h, state, ctx, z["inverse"][:, :1], e[:, :1])
            err.update(
                clip=m.eval_randn_clip_value,
                floor=m.eval_min_sampling_denoising_std,
                train_clip=m.randn_clip_value,
                train_floor=m.min_sampling_denoising_std,
            )
        p = []
        u = torch.cat([z[s][:, ::16] for s in pilot.SOURCES[:3]] + [z["redraw"]], 1)
        u = torch.cat([u, u[:, :1].expand(-1, 165 - u.shape[1], -1, -1)], 1)
        with k.share(m):
            if first:
                zero = torch.zeros_like(e)
                y = z["inverse"]
                for a in ("D", "N"):
                    d = generate(m, ctx, y, e, a + "0", k.call)
                    assert torch.equal(d, generate(m, ctx, y, zero, a + "0", k.call))
                    assert torch.equal(d, generate(m, ctx, y, zero, a + "S", k.call))
                err["NS"] = float(
                    (generate(m, ctx, y, e, "NS", k.call) - gen(m, ctx, y, e))
                    .abs()
                    .max()
                )
                err["D0"] = float(
                    (generate(m, ctx, u, None, "D0", k.call) - gen(m, ctx, u))
                    .abs()
                    .max()
                )
                assert max(err["NS"], err["D0"]) < 1e-6
                err["zero_equal"] = True
            for a in ARMS:
                if a[1] == "0":
                    p.append(self.graph[a](*ctx, u, e)[0][:, :76])
                else:
                    v = torch.cat(list(z.values()), 1)
                    p.append(self.graph[a](*ctx, v, e.repeat(1, 4, 1, 1, 1))[0])
            if first:
                err["rerun"] = max(
                    float((self.graph[a](*ctx, u, e)[0][:, :76] - p[i]).abs().max())
                    for i, a in [(0, "D0"), (2, "N0")]
                )
                assert err["rerun"] == 0
                self.err = err
            x = z["inverse"].flatten(0, 1)
            sd = []
            for j in range(5):
                t = m.ddim_t[j].expand(len(x)).contiguous()
                mu, lv = k.call(m, ctx, x, t, t.new_full(t.shape, j), False)
                raw = (0.5 * lv).exp()
                eff = raw.clamp_min(m.eval_min_sampling_denoising_std)
                eps = e[:, :, j].flatten(0, 1)
                step = (
                    eps.clamp(-m.eval_randn_clip_value, m.eval_randn_clip_value) * eff
                )
                sd.append(
                    torch.stack(
                        [
                            a.reshape(2, -1).mean(-1)
                            for a in (
                                raw,
                                eff,
                                (eps.abs() > m.eval_randn_clip_value).float(),
                                step.square(),
                            )
                        ],
                        1,
                    )
                )
                x = mu + step
            if first:
                err["Q64_Q256_NS"] = float(
                    (m.denorm_odo(x.clamp(-1, 1)).reshape_as(y) - p[3][:, :64])
                    .abs()
                    .max()
                )
        result = torch.cat(p, 1).cpu().numpy()
        delta = np.abs(result[:, :4] - self.data["anchor"][ids]).max(axis=(1, 2, 3))
        assert delta.max() < 0.001, delta
        if first:
            self.control = control.cpu().numpy()
            self.pair = pair
        return dict(
            p=result,
            delta=delta,
            step=torch.stack(sd, 1).cpu().numpy(),
            directions=torch.stack([norm(v) for v in z.values()], 1)
            .mean(-1)
            .cpu()
            .numpy(),
        )

    def verify(self, done, ids):
        for b, rec in enumerate(done):
            assert np.array_equal(
                (ade(rec["p"][:4], self.data["t"][ids[b]]) <= 0.5)
                & ok(rec["score"][:4]),
                self.data["recovered"][ids[b]],
            )
        replay.init()
        diff = []
        for j, r in enumerate(self.pair):
            a = score(r, self.control[j])
            geom = (ade(self.control[j], self.data["t"][ids[j], 0]) <= 0.5) & ok(
                a["score"]
            )
            for mask in [geom, ok(a["score"])]:
                vals = mask.reshape(2, 4)
                assert np.array_equal(vals[:, [0, 0]], vals[:, [1, 3]])
                diff.append(int((vals[:, 0] != vals[:, 2]).sum()))
        self.err["training_flip_h_f"] = diff
        put(self.out / f"parity{rank:02d}.json", self.err)


if __name__ == "__main__":
    tag = sys.argv[1]
    driver(
        Factor,
        root / "P2/P2.1" / tag,
        tag == "extra",
        int(sys.argv[2]) if len(sys.argv) > 2 else None,
    )
