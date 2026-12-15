"""Single-actor, single local policy. The corrected actions are scored inside GRPO and the pair objective."""

from pathlib import Path
import sys, os, math, copy

D = Path(__file__).resolve().parent
R = D.parent
sys.path[:0] = [str(R / "b14"), str(R / "unity14"), str(R / "seek93"), str(R)]
os.chdir(R / "b14")
import core as c
from core import torch, np, KEYS, metric, batch, load_cache, BatchFeature
from triad_policy import ReplayObjective, context, branch, eligibility, setup
from il87_pairs import pair_loss
from il87_common import make_e170
from reflect import reflect
from proposals import passes, recovery
from r2_fit import Policy
from r2_policy import A
from torch import nn
import torch.distributed as dist

C2 = Path(os.environ.get("C2_CKPT", "/data/c2/actor.ckpt"))


def create(tag, dev):
    assert tag in ("public", "e170")
    if tag == "e170":
        m = make_e170([], dev)
    else:
        m = c.make_model([], dev)
        w = c.retry(lambda: torch.load(C2, map_location="cpu", weights_only=True))
        assert w["global_step"] == 15000 and len(w["state_dict"]) == 347
        weights = {
            k.removeprefix("agent.action_head."): v for k, v in w["state_dict"].items()
        }
        missing, other = m.load_state_dict(weights, strict=False)
        assert (
            not other
            and len(missing) == 347
            and all(k.startswith("old_policy.") for k in missing)
        )
    m.train()
    setup(m)
    return m


def attributes(p, st, his, latent):
    n = len(p)
    st = st.reshape(-1, 8).expand(n, -1)
    his = his.reshape(-1, 12).expand(n, -1)
    v = torch.diff(p[:, :, :2], dim=1, prepend=p.new_zeros(n, 1, 2)) * 2
    speed = v.norm(dim=2)
    dist = p[:, -1, :2].norm(dim=1)
    yaw = p[:, :, 2]
    slip = v[:, :, 0] * yaw.sin() - v[:, :, 1] * yaw.cos()
    curv = yaw.diff(dim=1)
    rest = torch.stack(
        [
            dist,
            dist.log1p(),
            p[:, -1, 1].abs(),
            yaw[:, -1].abs(),
            speed.mean(1),
            speed.std(1, unbiased=False),
            speed.amin(1),
            speed.amax(1),
            speed[:, -2:].mean(1),
            speed[:, :2].mean(1),
            dist - 4 * st[:, 4],
            (dist + 1) / (4 * st[:, 4].clamp_min(0) + 1),
            curv.abs().amax(1),
            slip.norm(dim=1),
        ],
        1,
    )
    return torch.cat([st, his, p.flatten(1), speed, slip, curv, rest, latent], 1)


def shift(p, a):
    yaw = p[:, :, 2]
    amount = torch.maximum(a, -0.30 * p[:, -1, 0].clamp_min(0))
    d = amount[:, None] * (torch.arange(1, 9, device=p.device) / 8.0).square()
    y = torch.stack(
        [
            (p[:, :, 0] + d * yaw.cos()).clamp(-1.57, 65.17),
            (p[:, :, 1] + d * yaw.sin()).clamp(-19.68, 22.32),
            yaw,
        ],
        2,
    )
    return torch.where((a == 0)[:, None, None], p, y)


class Local(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = Policy(81, 512)
        self.register_buffer("grid", torch.from_numpy(A.copy()))
        self.register_buffer("moments", torch.zeros(2, 593, dtype=torch.float64))
        self.register_buffer("count", torch.zeros((), dtype=torch.float64))

    @torch.no_grad()
    def observe(self, x):
        x = x.double()
        raw = torch.stack([x.sum(0), x.square().sum(0)])
        if dist.is_initialized():
            dist.all_reduce(raw)
        self.moments.add_(raw)
        self.count.add_(
            len(x) * (dist.get_world_size() if dist.is_initialized() else 1)
        )

    def forward(self, x):
        mean, s = self.moments / self.count.clamp_min(1)
        norm = (
            (x - mean.float()) / (s - mean.square()).clamp_min(1e-6).sqrt().float()
        ).clamp(-5, 5)
        return self.net(norm[:, :81], norm[:, 81:])

    @torch.no_grad()
    def correct(self, p, a, latent, active=True):
        x = attributes(p, a.status_feature, a.his_traj, latent)
        if not active:
            return p, torch.zeros(len(p), device=p.device, dtype=torch.long)
        lp, _ = self(x)
        idx = (
            ((lp.softmax(-1) * self.grid).sum(-1, keepdim=True) - self.grid)
            .abs()
            .argmin(-1)
        )
        return shift(p, self.grid[idx]), idx

    def objective(self, x, reward):
        l, v = self(x)
        lp = l.log_softmax(-1)
        pi = lp.detach().exp()
        adv = (reward - (pi * reward).sum(1, keepdim=True)) / 0.15
        gain = -(pi * torch.exp(lp - lp.detach()) * adv).sum(1).mean()
        kl = (lp.exp() * (lp - self.net.prior.log_softmax(-1))).sum(1).mean()
        aux = (v - (reward - reward[:, :1]) / 0.15).square().mean()
        return gain + 0.035 * kl + 0.04 * aux


def target(y, p, st, grid):
    start = st.reshape(-1, 8)[:, 4:6].norm(dim=1)
    v = torch.diff(p[:, :, :2], dim=1, prepend=p.new_zeros(len(p), 1, 2)).norm(dim=2)
    first = v[:, :2].sum(1)
    last = v[:, -2:].sum(1)
    slow = (last <= start - 2.0) & (last <= first - 1.0)
    clear = (first <= start - 1.0) & (last > first)
    score, n, d, ep, t, com, ddc = y.unbind(-1)
    risk = (1.0 - n * d) + 0.55 * (1.0 - t) + 0.40 * (1.0 - com) + 0.15 * (1.0 - ddc)
    r = score - torch.where(clear, 0.55, 1.5)[:, None] * risk
    drop = slow[:, None] & passes(y[:, 0])[:, None] & (grid[None, :] > 0)
    return r - torch.where(
        drop, (5.0 / 12.0) * n * d * (ep - ep[:, :1]).clamp_min(0), 0.0
    )


@torch.no_grad()
def native(m, h, a):
    capture = []
    was = m.training
    m.eval()
    handle = m.action_decoder.register_forward_pre_hook(
        lambda _, inp: capture.append(inp[0].detach())
    )
    try:
        obs = BatchFeature(
            data=dict(status_feature=a.status_feature, his_traj=a.his_traj)
        )
        p = m.get_action(h, obs)["pred_traj"]
        assert len(capture) == 5
        return p, capture[-1].mean(1)
    finally:
        handle.remove()
        if was:
            m.train()
            m.set_frozen_modules_to_eval_mode()
            m.old_policy.eval()


@torch.no_grad()
def sample(m, local, row, seed, dev, active):
    m.metric_cache_loader.metric_cache_paths = {row["token"]: metric(row)}
    h, a, t = batch([row], dev)
    torch.manual_seed(seed)
    cache = {t[0]: load_cache(row)}
    ref = m._compute_core_pareto_reference_components(h, a, t, cache)
    z = torch.randn(6, 1, 16, 8, 3, device=dev)
    cap = []
    hook = m.action_decoder.register_forward_pre_hook(
        lambda _, args: cap.append(args[0].detach())
    )
    try:
        ch, p, mu, std, cost = branch(m, context(m, h, a), z[:, :, :12])
    finally:
        hook.remove()
    assert len(cap) == 5 and cost == 60
    latent = cap[-1].mean(1)

    def judge(q):
        s, b = m.reward_fn(q, t * len(q), cache, return_components=True)
        b["pdms"] = s
        return torch.stack([b[k].reshape(-1) for k in KEYS], 1), {
            k: v.reshape(-1)
            for k, v in b.items()
            if torch.is_tensor(v) and v.numel() == len(q)
        }

    adjusted, idx = local.correct(p, a, latent, active)
    s0, c0 = judge(adjusted[:8])
    anchors, c1 = judge(adjusted[8:])
    ok = passes(anchors)
    alt = torch.where(
        ok[:, None, None], reflect(m, mu[8:], std[8:], z[5, 0, 8:12]), z[5, 0, 12:]
    )
    other = (mu[8:] + std[8:] * alt.clamp(-5, 5)).clamp(-1, 1)
    proposed, _ = local.correct(m.denorm_odo(other), a, latent[8:], active)
    alternatives, _ = judge(proposed)
    b = {k: torch.cat([v, c1[k]]) for k, v in c0.items()}
    valid, eligible = eligibility(m, b, ref)
    sign = recovery(anchors, alternatives, ref["ref_ep"].reshape(-1)[0])
    sign *= ((other.abs() < 0.999999) & (ch[8:, -1].abs() < 0.999999)).all((1, 2))
    # Independent deployment draw of this same actor at this optimizer step.
    torch.manual_seed(seed + 8000000)
    anchor, hidden = native(m, h, a)
    cand = shift(anchor.expand(16, -1, -1), local.grid)
    y = torch.cat([judge(cand[:8])[0], judge(cand[8:])[0]])[None]
    x = attributes(anchor, a.status_feature, a.his_traj, hidden)
    r = target(y, anchor, a.status_feature, local.grid)
    assert x.shape == (1, 593) and r.shape == (1, 16) and torch.isfinite(r).all()
    # Keep the raw chain for likelihood ratios. Returns use the composed policy only.
    return dict(
        h=h,
        a=a,
        t=t,
        ref=ref,
        ch=ch,
        p=p,
        s=b["pdms"],
        c=b,
        valid=valid,
        eligible=eligible,
        n=12,
        cost=60,
        sign=sign,
        other=other,
        x=x,
        r=r,
        rate=(idx != 0).float().mean(),
        turn=ok.float().mean(),
        anchor=anchor,
        score_table=y,
    )


class Joint(nn.Module):
    def __init__(self, m, local):
        super().__init__()
        self.objective = ReplayObjective(m)
        self.local = local

    def forward(self, o, bc):
        main, vals = self.objective(o, bc)
        aux = pair_loss(self.objective.planner, o)
        adaptation = self.local.objective(o["x"], o["r"])
        extra = torch.stack(
            [
                aux.detach(),
                o["sign"].abs().sum(),
                adaptation.detach(),
                o["rate"],
                o["turn"],
            ]
        )
        return main + 0.01 * aux + adaptation, torch.cat([vals, extra])
