"""ReCogDrive IL only. DDIM fork before steps 4 or 5, with fresh suffix draws."""

import torch


def basis(m, mu, mode="tangent"):
    """Unit vector in standardized noise coordinates for progress along the predicted path."""
    t = (torch.arange(1, 9, dtype=mu.dtype, device=mu.device) / 8) ** 2
    yaw = (
        m.denorm_odo(mu)[:, :, 2]
        if mode == "tangent"
        else torch.zeros_like(mu[:, :, 2])
    )
    d = (
        torch.stack([yaw.cos(), (33.37 / 21) * yaw.sin(), torch.zeros_like(yaw)], -1)
        * t[None, :, None]
    )
    return d / d.flatten(1).norm(dim=1)[:, None, None]


def signed_vector(z, d, sign):
    """Half-normal projection. Balanced +/- labels leave the pooled marginal standard normal."""
    a = (z * d).sum((1, 2), keepdim=True)
    return z + (sign.reshape(-1, 1, 1) * a.abs() - a) * d


def context(m, h, a):
    assert m.config.sampling_method == "ddim" and len(m.ddim_t) == 5
    assert not any(
        (
            m.config.use_last_rd,
            m.config.use_last_vla,
            m.config.use_two_expert_slots,
            m.config.use_expert_features,
        )
    )
    assert m.randn_clip_value == 5 and m.final_action_clip_value == 1
    c = m._prepare_dit_context(h, None, training=m.training, allow_target_tokens=False)
    return (
        c["context_tokens"],
        m.his_traj_encoder(a.his_traj.unsqueeze(1)).repeat(1, 8, 1),
        m.ego_status_encoder(a.status_feature),
        c["context_mean"],
    )


def rev(m, ctx, x, i):
    n = len(x)
    ts = m.make_timesteps(n, m.ddim_t[i], x.device)
    idx = m.make_timesteps(n, i, x.device)
    r = [q.repeat_interleave(n // len(q), 0) for q in ctx]
    mu, lv, _ = m.p_mean_variance(x, ts, idx, *r[:3], False, context_mean=r[3])
    return mu, (lv * 0.5).exp().to(x)


@torch.no_grad()
def branch(m, ctx, z, roots=None, split=3, goal=None, floor=0.04):
    """z [6,B,G,8,3]. Parent of leaf j is j % roots. No repeated prefix inference."""
    _, b, g, _, _ = z.shape
    if roots is None:
        roots = g
    assert split in (3, 4) and g % roots == 0 and len(ctx[0]) == b
    x = z[0, :, :roots].flatten(0, 1)
    chain = [x]

    def expand(q):
        return q.unflatten(0, (b, roots)).repeat(1, g // roots, 1, 1).flatten(0, 1)

    cost = 0
    for i in range(5):
        cost += len(x)
        mu, s = rev(m, ctx, x, i)
        if i == split and g > roots:
            chain = [expand(q) for q in chain]
            mu, s = expand(mu), expand(s)
        e = z[i + 1, :, : len(mu) // b].flatten(0, 1)
        std = s.clamp(min=0.04 if i != 4 else floor)
        if i == 4 and goal == "signed":
            # Independent signs for each sibling pair up to the balanced partition.
            sign = (
                1
                - 2
                * (
                    (
                        torch.arange(g, device=mu.device)
                        // (roots if roots < g else g // 2)
                    )
                    % 2
                )
            ).repeat(b)
            e = signed_vector(e, basis(m, mu), sign)
        x = mu + std * e.clamp(-5, 5)
        if i == 4:
            x = x.clamp(-1, 1)
        chain.append(x)
    assert cost == b * (roots * (split + 1) + g * (4 - split))
    return torch.stack(chain, 1), m.denorm_odo(x), mu, std, cost


@torch.no_grad()
def guided(m, mu, std, z, delta, kind):
    """Metric target calibrated once from the old straight-line steering probes."""
    d = basis(m, mu, "axis" if kind == "axis" else "tangent")
    if kind == "random":
        d = torch.randn_like(z)
        d = d / d.flatten(1).norm(dim=1)[:, None, None]
    scale = delta / (3.2619127733064595 / 4)
    if kind == "tangent":
        axis = basis(m, mu, "axis")
        d = (
            d
            * (
                axis[:, -1, 0]
                / (d[:, -1, 0] ** 2 + (21 / 33.37 * d[:, -1, 1]) ** 2).sqrt()
            )[:, None, None]
        )

    def make(v):
        return m.denorm_odo((mu + std * (z + v * d).clamp(-5, 5)).clamp(-1, 1))

    return make(scale), make(-scale)
