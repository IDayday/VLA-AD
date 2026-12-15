from il87_pairs import *


@torch.no_grad()
def native(m, r, seed, dev):
    m.metric_cache_loader.metric_cache_paths = {r["token"]: metric(r)}
    h, a, t = batch([r], dev)
    torch.manual_seed(seed)
    cache = {t[0]: load_cache(r)}
    ref = m._compute_core_pareto_reference_components(h, a, t, cache)
    z = torch.randn(6, 1, 16, 8, 3, device=dev)
    ch, p, mu, std, cost = branch(m, context(m, h, a), z)
    s, c = m.reward_fn(p, t * 16, cache, return_components=True)
    c = {k: v for k, v in c.items() if torch.is_tensor(v) and v.numel() == 16}
    c["pdms"] = s
    valid, ok = eligibility(m, c, ref)
    return dict(
        h=h,
        a=a,
        t=t,
        ref=ref,
        ch=ch,
        p=p,
        s=s,
        c=c,
        valid=valid,
        eligible=ok,
        n=16,
        cost=cost,
    )


class Combined(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.obj = ReplayObjective(m)

    def forward(self, o):
        loss, vals = self.obj(o, 0.1)
        aux = loss.detach().new_zeros(())
        if o["n"] == 12:
            aux = pair_loss(self.obj.planner, o)
        counts = [o.get("actions", []).count(j) for j in (1, 2)]
        npairs = float(o["sign"].abs().sum()) if "sign" in o else 0.0
        return loss + 0.01 * aux, torch.cat(
            [vals, aux.detach().reshape(1), vals.new_tensor(counts + [npairs])]
        )
