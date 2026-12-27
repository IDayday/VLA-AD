"""A pooled clipped control. B-F use a shared R28 global estimator."""
import torch
import joint28
from dial_pair_credit import torch_bonus

MODES = {"C":"single", "D":"repeat", "E":"set_only", "F":"pair"}
WEIGHT = 0.05


def update_loss(arm, logits, prior, z, law, s, eligible, old_logp=None):
    # Columns from label.execute. Y is measured after tracking.
    r = s[...,0].detach()
    w = (s[...,7] > .5) & (s[...,8] == z)
    lp = law["logp"]
    b = len(r)
    bonus = r.new_zeros(b)
    coef = torch.zeros_like(r)
    if arm == "A":
        if old_logp is None:
            raise ValueError("A requires the actual behavior path log probability")
        adv = (r-r.mean(1,keepdim=True))/r.std(1,keepdim=True,unbiased=False).clamp_min(1.e-6)
        logratio = lp-old_logp.detach()
        # Avoid exp overflow on the clipped positive side. The negative
        # advantage branch remains unbounded as in ordinary clipped PPO.
        pos = torch.minimum(logratio, lp.new_tensor(1.2).log())
        neg = torch.maximum(logratio, lp.new_tensor(.8).log())
        surrogate = adv*torch.where(adv>=0,pos,neg).exp()
        kl = law["kl"].mean()
        route_kl = kl.new_zeros(())
        loss = -surrogate.mean()/120 + .02*kl
    else:
        base = joint28.loss("global", logits, prior, z, law, r, alpha=0.)
        loss, adv = base["loss"], base["advantage"]
        kl, route_kl = base["kl"], base["route_kl"]
        if arm != "B":
            route, actor, bonus, a = torch_bonus(
                logits, lp.reshape(b,8,2), (w*r).reshape(b,8,2), eligible, MODES[arm])
            loss = loss + WEIGHT*(route+actor/120.)
            coef = a.reshape(b,16)
    with torch.no_grad():
        counts = torch.stack([r.sum(), (s[...,7]>.5).sum(), w.sum(), (w & (r>=.9)).sum(),
            eligible.sum(), bonus.sum(), (coef>0).sum(), coef.sum(), (adv>0).sum(),
            (adv==0).sum(), loss.detach()*b, kl.detach()*b, route_kl.detach()*b])
    return loss, counts


FIELDS = ["sum_S01", "n_F", "n_W", "n_W90", "n_eligible", "sum_bonus",
          "n_active_coef", "sum_coef", "n_adv_pos", "n_adv_zero",
          "sum_loss", "sum_KL", "sum_route_KL"]

