"""Two interventions at a fixed cost of 16 native trajectories and four same-prefix leaves."""

from il87_pairs import (
    pair_loss,
    ReplayObjective,
    eligibility,
    KEYS,
    torch,
    branch,
    batch,
    metric,
    load_cache,
    context,
)
from reflect import reflect
from rules import relative, passes

ARMS = {
    "A0B0": (False, False),
    "A1B0": (True, False),
    "A0B1": (False, True),
    "A1B1": (True, True),
}


def gate(m, mu, plans, scores):
    # Consult only independent evidence. The four anchor terminal draws, their scores and
    # the proposed terminal draws cannot influence the route taken by their own branch.
    nominal = m.denorm_odo(mu[8:12].clamp(-1.0, 1.0))
    others = torch.cat((plans[:8], plans[12:16]), 0)
    evidence = torch.cat((scores[:8], scores[12:16]), 0)
    distance = (nominal[:, None, :, :2] - others[None, :, :, :2]).square().sum((2, 3))
    return passes(evidence)[distance.argmin(1)]


@torch.no_grad()
def draw(m, arm, row, seed, dev):
    adaptive, pref = ARMS[arm]
    m.metric_cache_loader.metric_cache_paths = {row["token"]: metric(row)}
    h, a, t = batch([row], dev)
    torch.manual_seed(seed)
    cache = {t[0]: load_cache(row)}
    ref = m._compute_core_pareto_reference_components(h, a, t, cache)
    z = torch.randn(6, 1, 16, 8, 3, device=dev)
    ch, p, mu, std, cost = branch(m, context(m, h, a), z)
    assert cost == 80

    def judge(x):
        values, cols = m.reward_fn(x, t * len(x), cache, return_components=True)
        cols["pdms"] = values
        return torch.stack([cols[k].reshape(-1) for k in KEYS], 1), {
            k: v.reshape(-1)
            for k, v in cols.items()
            if torch.is_tensor(v) and v.numel() == len(x)
        }

    y, cols = judge(p)
    ok = gate(m, mu, p, y)
    local = ok if adaptive else torch.zeros_like(ok)
    fresh = torch.randn(
        4,
        8,
        3,
        device=dev,
        generator=torch.Generator(device=dev).manual_seed(913914000 + seed),
    )
    mirrored = reflect(m, mu[8:12], std[8:12], z[5, 0, 8:12])
    eps = torch.where(local[:, None, None], mirrored, fresh)
    other = (mu[8:12] + std[8:12] * eps.clamp(-5, 5)).clamp(-1, 1)
    alt = m.denorm_odo(other)
    y2, cols2 = judge(alt)
    assert set(cols) == set(cols2)
    c = {key: torch.cat([cols[key], cols2[key]]) for key in cols}
    valid, eligible = eligibility(m, c, ref)
    signs = relative(y[8:12], y2, ref["ref_ep"].reshape(-1)[0])
    signs = signs * ((other.abs() < 0.999999) & (ch[8:12, -1].abs() < 0.999999)).all(
        (1, 2)
    )
    extra = torch.cat([ch[8:12, :-1], other[:, None]], 1)
    return dict(
        h=h,
        a=a,
        t=t,
        ref=ref,
        ch=torch.cat([ch, extra]),
        p=torch.cat([p, alt]),
        s=c["pdms"],
        c=c,
        valid=valid,
        eligible=eligible,
        n=20,
        cost=cost,
        sign=signs,
        other=other,
        local=local,
        weight=0.01 if pref else 0.0,
        route=ok,
        mu=mu,
        table=y,
    )


class FactorObjective(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.obj = ReplayObjective(m)

    def forward(self, o):
        loss, log = self.obj(o, 0.1)
        # Apply the same reference-regularized pair loss to both samplers.
        aux = pair_loss(self.obj.planner, o)
        stats = torch.stack(
            [
                aux.detach(),
                o["local"].float().sum(),
                o["route"].float().sum(),
                o["sign"].abs().sum(),
            ]
        )
        return loss + o["weight"] * aux, torch.cat([log, stats])
