"""Finite-menu losses under permutations of the unprotected reward tail."""
import math

import torch
from torch.nn import functional as F

from direct_actor import coordinates

MODES = ("rank_true", "rank_orbit", "rank_sample", "rank_censor", "rank_mean", "single", "minimax")


def _ascending_ids(actions, scores, ids):
    order = ids.argsort(dim=1, stable=True)
    ordered = ids.gather(1, order)
    new = F.pad(ordered[:, 1:] != ordered[:, :-1], (1, 0), value=True)
    rows = torch.arange(len(ids), device=ids.device)[:, None]
    return actions[rows, order], scores.gather(1, order), new


@torch.no_grad()
def audit_duplicates(actions, scores, ids, *, strict=True):
    """Synchronize only for an optional exact audit of raw labels and trajectories."""
    a, q, new = _ascending_ids(actions, scores, ids)
    repeat = ~new[:, 1:]
    commands = (a[:, 1:] != a[:, :-1]).flatten(2).any(2) & repeat
    rewards = (q[:, 1:] != q[:, :-1]) & repeat
    result = {
        "rows": len(ids),
        "duplicate_occurrences": int(repeat.sum()),
        "command_disagreements": int(commands.sum()),
        "score_disagreements": int(rewards.sum()),
        "affected_rows": int((commands | rewards).any(1).sum()),
        "nonfinite_actions": int((~a.isfinite()).any(dim=(-1, -2)).sum()),
        "nonfinite_scores": int((~q.isfinite()).sum()),
    }
    if strict and any(result[k] for k in ("command_disagreements", "score_disagreements",
                                         "nonfinite_actions", "nonfinite_scores")):
        raise ValueError(f"Inconsistent static menu: {result}")
    return result


def _margin(signed, margin):
    return F.softplus(signed / margin) / math.log(2.)


def _score_order(q, valid):
    order = q.masked_fill(~valid, torch.inf).argsort(dim=1, stable=True)
    ordered = q.gather(1, order)
    jump = (ordered[:, 1:] > ordered[:, :-1]) & valid.gather(1, order[:, 1:])
    return order, ordered, jump


def _thresholds(q, valid, bank, distance, margin):
    """Nearest positive and negative for all nonzero adjacent reward gaps."""
    order, ordered, jump = _score_order(q, valid)
    minus = order.cummin(1).values[:, :-1]
    plus = order.flip(1).cummin(1).values.flip(1)[:, 1:]
    rows = torch.arange(len(q), device=q.device)[:, None]
    length = (bank[rows, plus] - bank[rows, minus]).norm(dim=-1).clamp_min(.05)
    error = (distance.gather(1, plus) - distance.gather(1, minus)) / length
    return ordered, jump, _margin(error, margin)


@torch.no_grad()
def _sample(q, low, generator):
    """In-row ranks of one uniform global permutation are uniform and independent."""
    b, k = q.shape
    random_order = torch.randperm(b * k, device=q.device, generator=generator).view(b, k)
    source = random_order.masked_fill(~low, b * k).argsort(dim=1, stable=True)
    destination = (low.long().cumsum(1) - 1).clamp_min(0)
    return torch.where(low, q.gather(1, source.gather(1, destination)), q)


@torch.no_grad()
def _rank_mean(q, valid, low, floor, span):
    order, _, jump = _score_order(q, valid)
    rank = F.pad(jump.long().cumsum(1), (1, 0))
    distinct_rank = rank.float() / jump.sum(1, keepdim=True).clamp_min(1)
    ordered_r = floor[:, None] + span[:, None] * distinct_rank
    r = torch.empty_like(q).scatter_(1, order, ordered_r)
    average = r.masked_fill(~low, 0.).sum(1, keepdim=True) / low.sum(1, keepdim=True).clamp_min(1)
    return torch.where(low, average, r)


@torch.no_grad()
def _tail_weights(low, valid, tail_jumps):
    """Sum probabilities of the first label switch over all tail thresholds."""
    b, k = low.shape
    axis = torch.arange(k - 1, device=low.device)
    count_low = low.sum(1)[:, None, None]
    # At ascending jump i, i+1 valid sites lie below the threshold. A tail
    # threshold has only low sites below it and all protected sites above it.
    good = (count_low - (axis + 1)[None, :, None]).clamp_min(0)
    bad = count_low - good
    remaining = (count_low - axis[None, None, :]).clamp_min(1)
    prefix_low = low.long().cumsum(1)[:, :-1]
    lookup = prefix_low[:, None, :].expand(b, k - 1, k - 1)
    prefix_remaining = (count_low - prefix_low[:, None, :]).clamp_min(1)
    low_next = valid[:, None, 1:] & low[:, None, 1:]
    negative_prefix = prefix_low.eq(axis[None] + 1)[:, None, :]
    fixed_positive_next = valid[:, None, 1:] & ~low[:, None, 1:]

    def prefix(initial):
        factors = (initial - axis[None, None, :]).clamp_min(0) / remaining
        prob = F.pad(factors.cumprod(2), (1, 0), value=1.)
        return prob.gather(2, lookup)

    right_is_negative = (prefix(good) * (bad / prefix_remaining) * low_next
                         * tail_jumps[:, :, None]).sum(1)
    next_is_good = torch.where(fixed_positive_next, 1., good / prefix_remaining)
    right_is_positive = (prefix(bad) * next_is_good * negative_prefix * valid[:, None, 1:]
                         * tail_jumps[:, :, None]).sum(1)
    return right_is_negative, right_is_positive


def _minimax(bank, point, q, valid):
    # Pair lengths and maximum violations are unweighted by reward magnitude.
    # ID order resolves exact ties between equally violating pairs.
    pair_indices = torch.triu_indices(q.shape[1], q.shape[1], 1, device=q.device)
    with torch.no_grad():
        best = point.new_zeros(len(q))
        selected = torch.zeros(len(q), dtype=torch.long, device=q.device)
        block_size = 1024
        for offset in range(0, pair_indices.shape[1], block_size):
            i, j = pair_indices[:, offset:offset + block_size]
            gap = q[:, i] - q[:, j]
            origin = bank[:, i]
            direction = bank[:, j] - origin
            norm = direction.norm(dim=-1)
            usable = valid[:, i] & valid[:, j] & (gap.abs() >= .15) & (norm > 1.e-9)
            # This projection avoids subtracting squared distances when two
            # commands nearly coincide relative to the planned point.
            projection = ((point[:, None] - origin - .5 * direction) * direction).sum(-1)
            signed = projection * gap.sign() / torch.where(usable, norm, 1.)
            local, local_index = signed.masked_fill(~usable, 0.).max(1)
            selected = torch.where(local > best, local_index + offset, selected)
            best = torch.maximum(local, best)
        i, j = pair_indices[:, selected]
        row = torch.arange(len(q), device=q.device)
        origin = bank[row, i]
        direction = bank[row, j] - origin
        denominator = torch.where(best > 0, direction.norm(dim=-1), 1.)
        unit = direction * ((q[row, i] - q[row, j]).sign() / denominator)[:, None]
    signed = ((point - origin - .5 * direction) * unit).sum(-1)
    return torch.where(best > 0, signed, 0.)


def tail_objective(plan, actions, scores, ids, mode, *, margin=.25, band=.10, generator=None):
    """Return the mean loss and mean exact raw nearest-menu regret."""
    if mode not in MODES or not math.isfinite(margin) or margin <= 0 or not math.isfinite(band) or band < 0:
        raise ValueError("Unknown tail objective or invalid margin/band")
    if (plan.ndim != 3 or plan.shape[1:] != (8, 3) or not plan.shape[0]
            or actions.ndim != 4 or actions.shape[0] != plan.shape[0] or actions.shape[2:] != (8, 3)
            or scores.shape != actions.shape[:2] or ids.shape != scores.shape or not scores.shape[1]
            or ids.dtype not in (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8)):
        raise ValueError("Expected B×8×3 plans, B×K×8×3 actions, and B×K scores and integer IDs")
    with torch.autocast(device_type=plan.device.type, enabled=False):
        a, raw_q, unique = _ascending_ids(actions.detach(), scores.detach().float(), ids)
        bank = coordinates(a)
        point = coordinates(plan)
        distance = .5 * (point[:, None] - bank).square().sum(2)
        best = raw_q.masked_fill(~unique, -torch.inf).amax(1)
        floor = raw_q.masked_fill(~unique, torch.inf).amin(1)
        span = best - floor
        near = distance.detach().masked_fill(~unique, torch.inf).argsort(dim=1, stable=True)
        q = raw_q.gather(1, near)
        regret = (best - q[:, 0]).mean()
        if q.shape[1] == 1:
            return distance.sum() * 0., regret
        if mode == "minimax":
            return _minimax(bank, point, raw_q, unique).mean(), regret
        if mode == "rank_sample":
            tail = unique & (raw_q < best[:, None] - band)
            q = _sample(raw_q, tail, generator).gather(1, near)

        rows = torch.arange(len(plan), device=plan.device)[:, None]
        bank, distance, unique = bank[rows, near], distance.gather(1, near), unique.gather(1, near)
        high = unique & (q >= best[:, None] - band)
        low = unique & ~high
        if mode == "single":
            minus = low.int().argmax(1, keepdim=True)
            plus = high.int().argmax(1, keepdim=True)
            length = (bank[rows, plus] - bank[rows, minus]).norm(dim=-1).clamp_min(.05)
            error = (distance.gather(1, plus) - distance.gather(1, minus)) / length
            return (span * low.any(1) * _margin(error[:, 0], margin)).mean(), regret

        if mode == "rank_censor":
            q = torch.where(low, floor[:, None], q)
        elif mode == "rank_mean":
            q = _rank_mean(q, unique, low, floor, span)
        ordered, jump, values = _thresholds(q, unique, bank, distance, margin)
        if mode == "rank_mean":
            gaps = (ordered[:, 1:] - ordered[:, :-1]).masked_fill(~jump, 0.)
            return (gaps * values).sum(1).mean(), regret

        count = jump.sum(1).clamp_min(1)
        if mode != "rank_orbit":
            return (span * (jump * values).sum(1) / count).mean(), regret

        tail_jumps = jump & (ordered[:, :-1] < best[:, None] - band)
        w_negative, w_positive = _tail_weights(low, unique, tail_jumps)
        length = (bank[:, :1] - bank[:, 1:]).norm(dim=-1).clamp_min(.05)
        error = (distance[:, :1] - distance[:, 1:]) / length
        low_part = (w_negative * _margin(error, margin) + w_positive * _margin(-error, margin)).sum(1)
        fixed_part = ((jump & ~tail_jumps) * values).sum(1)
        return (span * (low_part + fixed_part) / count).mean(), regret
