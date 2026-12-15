from il87_pairs import *
from reflect import reflect
from rules import relative, match_count


def passes(y):
    return (
        (y[:, 1] == 1)
        & (y[:, 2] == 1)
        & (y[:, 4] == 1)
        & (y[:, 5] == 1)
        & (y[:, 6] >= 0.95)
    )


@torch.no_grad()
def draw_new(m, arm, row, seed, dev):
    m.metric_cache_loader.metric_cache_paths = {row["token"]: metric(row)}
    h, a, t = batch([row], dev)
    torch.manual_seed(seed)
    cache = {t[0]: load_cache(row)}
    ref = m._compute_core_pareto_reference_components(h, a, t, cache)
    z = torch.randn(6, 1, 16, 8, 3, device=dev)
    ch, p, mu, std, cost = branch(m, context(m, h, a), z[:, :, :12])
    assert cost == 60

    def judge(x):
        scores, components = m.reward_fn(x, t * len(x), cache, return_components=True)
        components["pdms"] = scores
        return torch.stack([components[k].reshape(-1) for k in KEYS], 1), {
            k: v.reshape(-1)
            for k, v in components.items()
            if torch.is_tensor(v) and v.numel() == len(x)
        }

    assert arm in ("Relative", "PlainMatched")
    s0, c0 = judge(p[:8])
    anchors, c1 = judge(p[8:12])
    local = (
        passes(anchors)
        if arm == "Relative"
        else torch.zeros(4, dtype=torch.bool, device=dev)
    )
    # Only the four detached siblings are selected using anchor outcomes, never the 12 policy-gradient candidates.
    alt = torch.where(
        local[:, None, None], reflect(m, mu[8:], std[8:], z[5, 0, 8:12]), z[5, 0, 12:]
    )
    samples = m.denorm_odo((mu[8:] + std[8:] * alt.clamp(-5, 5)).clamp(-1, 1))
    proposals, _ = judge(samples)
    actions = local.to(torch.int).cpu().numpy()
    table = torch.cat([s0, anchors])
    c = {k: torch.cat([v, c1[k]]) for k, v in c0.items()}
    assert all(torch.equal(c[k], table[:, j]) for j, k in enumerate(KEYS))
    valid, ok = eligibility(m, c, ref)
    rule = relative if arm == "Relative" else pair_labels
    labels = rule(anchors, proposals, ref["ref_ep"].reshape(-1)[0])
    # Invert the fixed affine normalization; exclude clipped endpoints from Gaussian preferences.
    other = ch[8:, -1].clone()
    xyz = m.denorm_odo(torch.ones_like(other)) - m.denorm_odo(torch.zeros_like(other))
    assert (xyz != 0).all()
    other = (samples - m.denorm_odo(torch.zeros_like(other))) / xyz
    assert torch.allclose(m.denorm_odo(other), samples, atol=1.0e-5)
    ok_pair = ((other.abs() < 0.999999) & (ch[8:, -1].abs() < 0.999999)).all((1, 2))
    labels = labels * ok_pair
    if arm == "PlainMatched":
        labels = match_count(anchors, proposals, ok_pair, labels, seed)
    return dict(
        h=h,
        a=a,
        t=t,
        ref=ref,
        ch=ch,
        p=p,
        s=c["pdms"],
        c=c,
        valid=valid,
        eligible=ok,
        n=12,
        cost=60,
        sign=labels,
        other=other,
        actions=actions.tolist(),
    )
