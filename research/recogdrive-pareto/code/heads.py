# Single-head experiment objectives. No simulator is called from the prediction functions.
import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.functional import softplus
from r2_fit import Policy, utility, get_x, normalize, decide, net_predict
from r2_policy import A

DEVICE = "cpu"


def slots():
    order = A.argsort()
    assert np.all(np.diff(A[order]) > 0)
    pos = order.argsort()
    return order[(pos - 1).clip(0, len(A) - 1)], order[(pos + 1).clip(0, len(A) - 1)]


def admissible(v):
    return (
        (v[..., 1] == 1)
        & (v[..., 2] == 1)
        & (v[..., 4] == 1)
        & (v[..., 5] == 1)
        & (v[..., 6] >= 0.95)
    )


def motion(plan, st):
    xy = np.concatenate([np.zeros_like(plan[:, :1, :2]), plan[:, :, :2]], 1)
    speed = 2.0 * np.linalg.norm(np.diff(xy, axis=1), axis=2)
    initial = np.linalg.norm(st[:, 4:6], axis=1)
    end = speed[:, -2:].mean(1)
    turn = np.max(np.abs(np.unwrap(plan[:, :, 2], axis=1)), axis=1) >= np.pi / 6
    # Mutually exclusive and exhaustive, using observable proxies only.
    return np.select(
        [initial < 1.0, turn, end <= initial - 2.0, end >= initial + 2.0],
        ["low_start", "large_heading", "decelerating", "accelerating"],
        default="steady",
    )


def targets(y, p, st):
    speed = np.linalg.norm(st[:, 4:6], axis=1)
    v = np.linalg.norm(
        np.diff(p[:, :, :2], axis=1, prepend=np.zeros_like(p[:, :1, :2])), axis=2
    )
    first = v[:, :2].sum(1)
    last = v[:, -2:].sum(1)
    slow = (last <= speed - 2.0) & (last <= first - 1.0)
    clear = (first <= speed - 1.0) & (last > first)
    u = utility(y, np.where(clear, 0.55, 1.5)[:, None])
    gain = (
        (5.0 / 12.0)
        * y[:, :, 1]
        * y[:, :, 2]
        * np.maximum(0.0, y[:, :, 3] - y[:, 0:1, 3])
    )
    ok = admissible(y)
    hold = slow[:, None] & ok[:, 0:1] & (A[None, :] > 0)
    l, r = slots()
    # Preserve progress when a braking anchor and the entire positive interval,
    # including the next larger simulated action, pass the driving checks.
    pos = np.where(A > 0)[0]
    assert np.all(np.diff(A[pos]) > 0)
    safe = np.zeros_like(ok)
    safe[:, pos] = np.logical_and.accumulate(ok[:, pos], axis=1) & ok[:, r[pos]]
    safe[:, pos[-1]] = False
    raw = u - np.where(hold, gain, 0.0)
    release = u - np.where(hold & ~safe, gain, 0.0)

    # Finite robustness to one-step execution error. The unchanged plan remains exact.
    def smooth(a):
        q = 0.5 * a + 0.25 * (a[:, l] + a[:, r])
        q[:, 0] = a[:, 0]
        return q

    out = [raw, release, smooth(raw), smooth(release)]
    assert all(np.array_equal(x[:, 0], raw[:, 0]) and np.isfinite(x).all() for x in out)
    assert np.all(release >= raw - 1e-8) and not ((release > raw + 1e-8) & ~ok).any()
    return out, dict(
        slow=int(slow.sum()),
        released=int((release > raw + 1e-8).sum()),
        scenes=int((release > raw + 1e-8).any(1).sum()),
    )


def loss_terms(logits, value, prior, r, sign, w, pair, focus):
    # Same full categorical expectation as the original one-step R2, then add two isolated interventions.
    lp = logits.log_softmax(-1)
    pi = lp.detach().exp()
    adv = (r - (pi * r).sum(1, keepdim=True)) / 0.15
    gain = -(pi * torch.exp(lp - lp.detach()) * adv).sum(1)
    kl = (lp.exp() * (lp - prior)).sum(1)
    aux = (value - (r - r[:, :1]) / 0.15).square().mean(1)
    diff = lp - prior
    pref = (F.softplus(-0.5 * sign * (diff - diff[:, :1])) * sign.abs()).sum(
        1
    ) / sign.abs().sum(1).clamp_min(1.0)
    l = gain + 0.035 * kl + 0.04 * aux
    if pair:
        l = l + 0.04 * pref
    if focus:
        l = l * w
    return l.mean(), torch.stack([kl.mean(), aux.mean(), pref.mean()]).detach()


def fit_original(buf, seed, pair, focus):
    x, z, r, sign, w = buf
    torch.manual_seed(seed)
    model = Policy(x.shape[-1], z.shape[-1]).to(DEVICE)
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.0015, weight_decay=0.01, foreach=False
    )
    prior = model.prior.log_softmax(-1)
    for epoch in range(10):
        stats = []
        for j in torch.randperm(len(x), device=DEVICE).split(256):
            logits, value = model(x[j], z[j])
            loss, trace = loss_terms(
                logits, value, prior, r[j], sign[j], w[j], pair, focus
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True, foreach=False
            )
            opt.step()
            stats.append(trace)
        last = torch.stack(stats).mean(0).cpu().tolist()
        assert np.isfinite(last).all()
    return model.eval().cpu(), last


def labels(y, u):
    # The order of actions is 0, then positive in increasing amplitude, then negative.
    ok = admissible(y)
    raw = y[:, :, 0]
    progress = y[:, :, 3]
    count = len(ok)
    l, r = slots()
    far = np.where(A > 0, r, l)
    far[0] = 0
    assert np.all(np.abs(A[far]) >= np.abs(A)) and np.all(A * A[far] >= 0)
    # Maintain a margin only when the next larger same-direction shift fails.
    edge = ok & ~ok[:, far] & ok[:, 0:1]
    assert not edge[:, 0].any()
    reserve = u - 0.5 * np.where(edge, np.maximum(raw - raw[:, far], 0.0), 0.0)
    assert np.array_equal(reserve[:, 0], u[:, 0]) and np.all(reserve <= u)
    # Prioritize one within-scene comparison. Never teach an infeasible winner.
    i = np.arange(count)
    pos = np.where(A > 0)[0]
    stop = np.where(~ok[:, pos], pos[None], len(pos) + 1).min(1)
    has_stop = (stop <= len(pos)) & ok[:, 0]
    stop = np.where(has_stop, stop, 0)
    prev = l[stop]
    assert np.all(ok[i[has_stop], prev[has_stop]])
    hazard = has_stop & (raw[i, prev] > raw[i, stop] + 0.003)
    valid = ok & (raw > raw[:, :1] + 0.003) & (u > u[:, :1] + 0.003)
    efficient = (
        valid
        & (progress >= progress[:, :1] + 0.02)
        & (A[None, :] > 0)
        & (A[None, :] < np.where(has_stop, stop, len(pos) + 1)[:, None])
    )
    useful = np.where(ok[:, :1], efficient, valid)
    move = np.where(useful, np.abs(A)[None, :], np.inf).argmin(1)
    move = np.where(useful.any(1), move, 0)
    win = np.where(hazard, prev, move)
    lose = np.where(hazard, stop, 0)
    active = win != lose
    assert np.all(ok[i, win][active]) and np.all(
        (raw[i, win] - raw[i, lose])[active] > 0.002999
    )
    stats = dict(
        n=count,
        margin_scenes=int((reserve < u).any(1).sum()),
        active=int(active.sum()),
        risk=int(hazard.sum()),
        recovery=int((active & ~ok[:, 0]).sum()),
        progress=int((active & ok[:, 0] & ~hazard).sum()),
    )
    assert stats["risk"] + stats["recovery"] + stats["progress"] == stats["active"]
    return reserve, np.stack([win, lose], 1), stats


def fit(x, z, u, pairs, seed):
    x, z, u = [torch.as_tensor(v, dtype=torch.float32) for v in (x, z, u)]
    if pairs is None:
        return fit_original(
            [x, z, u, torch.zeros_like(u), torch.ones(len(u))], seed, False, False
        )[0]
    torch.manual_seed(seed)
    model = Policy(x.shape[1], z.shape[1])
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.0015, weight_decay=0.01, foreach=False
    )
    prior = model.prior.log_softmax(-1)
    ab = torch.as_tensor(pairs, dtype=torch.int64)
    zeros = torch.zeros_like(u)
    w = torch.ones(len(u))
    for _ in range(10):
        for j in torch.randperm(len(x)).split(256):
            logits, v = model(x[j], z[j])
            base, _ = loss_terms(logits, v, prior, u[j], zeros[j], w[j], False, False)
            diff = (logits - model.prior).gather(1, ab[j])
            mask = ab[j, 0] != ab[j, 1]
            loss = (
                base + 0.04 * (softplus(-0.5 * (diff[:, 0] - diff[:, 1])) * mask).mean()
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True, foreach=False
            )
            opt.step()
    return model.eval()
