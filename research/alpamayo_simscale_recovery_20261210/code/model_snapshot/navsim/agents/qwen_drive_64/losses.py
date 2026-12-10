"""Masked multi-target WTA regression and independently labeled scorer losses."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import distributed as dist
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F

from .model import wrap_angle
from .scorer_supervision import ranking_top_region


@dataclass
class GeneratorLossConfig:
    matching: str = 'hungarian'
    xy_scale: float = 10.
    yaw_weight: float = .2
    speed_weight: float = .1
    limits_weight: float = .01
    anchor_weight: float = .001
    anchor_warmup_steps: int = 5000
    imitation_weight: float = .1
    proposal_quality_weight: float = 0.
    selective_proposal_quality_weight: float = 0.
    interval: float = .5
    maximum_speed: float = 40.
    maximum_acceleration: float = 10.
    maximum_yaw_rate: float = 1.5


def trajectory_distance(predictions, targets, c):
    """[K,T,3] x [M,T,3] -> [K,M], with circular low-speed-aware yaw."""
    xy = F.smooth_l1_loss(predictions[:, None, :, :2].expand(-1, len(targets), -1, -1) / c.xy_scale, targets[None, :, :, :2].expand(len(predictions), -1, -1, -1) / c.xy_scale, reduction='none').mean((-1, -2))
    velocity = torch.diff(torch.cat([torch.zeros_like(targets[:, :1, :2]), targets[..., :2]], 1), dim=1) / c.interval
    yaw_weight = .1 + .9 * (velocity.norm(dim=-1) / 2.).clamp(0, 1)
    angle = wrap_angle(predictions[:, None, :, 2] - targets[None, :, :, 2])
    return xy + c.yaw_weight * (F.smooth_l1_loss(angle, torch.zeros_like(angle), reduction='none') * yaw_weight[None]).mean(-1)


def match_targets(predictions, targets, valid, weights, c):
    matches = []
    for p, t, mask, weight in zip(predictions, targets, valid, weights):
        ids = torch.where(mask)[0]
        if len(ids) > len(p):
            raise ValueError('injective target supervision requires M <= K')
        if not len(ids):
            matches.append((ids, ids))
            continue
        cost = trajectory_distance(p.detach().float(), t[ids].float(), c)
        if c.matching == 'hungarian':
            matrix = cost * weight[ids][None]
            pi, ti = linear_sum_assignment(matrix.cpu().numpy())
            pi = torch.as_tensor(pi, device=p.device)
            ti = ids[torch.as_tensor(ti, device=p.device)]
        elif c.matching == 'nearest_wta':
            pi = cost.argmin(0)
            ti = ids
        else:
            raise ValueError(c.matching)
        matches.append((pi, ti))
    return matches


def generator_loss(outputs, batch, anchors, step, c=None):
    c = c or GeneratorLossConfig()
    p = outputs['trajectories'].float()
    t = batch['targets'].float()
    mask = batch['target_mask'].bool()
    demonstration = batch['imitation_target_mask'].bool() & mask
    weight = batch.get('target_weights', torch.ones_like(mask, dtype=p.dtype)).float()
    quality_targets = batch.get('proposal_quality_targets', t).float()
    quality_mask = batch.get('proposal_quality_target_mask', mask).bool()
    if not torch.isfinite(p).all() or not torch.isfinite(t[mask]).all():
        raise ValueError('nonfinite valid trajectory')
    if not (weight[mask] > 0).all():
        raise ValueError('valid targets require positive sample weights')
    matches = match_targets(p, t, mask, weight, c)
    zero = p.sum() * 0.
    regression, speed, imitation, proposal_quality, selective_quality = [], [], [], [], []
    repair_queries = 0
    unmatched = torch.ones(p.shape[:2], device=p.device, dtype=torch.bool)
    usage = torch.zeros(p.shape[1], device=p.device)
    for b, (pi, ti) in enumerate(matches):
        if not len(ti): continue
        w = weight[b, ti]; w = w / w.sum()
        cost = trajectory_distance(p[b, pi], t[b, ti], c).diagonal()
        regression.append((cost * w).sum())
        if c.proposal_quality_weight > 0:
            # Cover the good teacher modes through the ordinary assignment,
            # while every proposal also learns a nearby feasible teacher path.
            # This supervises all64 outputs, including the unmatched queries.
            targets = t[b, mask[b]]
            all_cost = trajectory_distance(p[b], targets, c)
            proposal_quality.append(all_cost.min(-1).values.mean())
        if c.selective_proposal_quality_weight > 0 and quality_mask[b].any():
            # Current independently scored low-quality proposals only. Keep
            # the ordinary injective coverage assignment responsible for its
            # matched queries; already HQ proposals receive no repair term.
            repair = batch['candidate_repair_mask'][b].bool().clone()
            repair[pi] = False
            if repair.any():
                nearby = trajectory_distance(p[b, repair], quality_targets[b, quality_mask[b]], c)
                selective_quality.append(nearby.min(-1).values.mean())
                repair_queries += int(repair.sum())
        pv = torch.diff(torch.cat([torch.zeros_like(p[b, pi, :1, :2]), p[b, pi, :, :2]], 1), dim=1) / c.interval
        tv = torch.diff(torch.cat([torch.zeros_like(t[b, ti, :1, :2]), t[b, ti, :, :2]], 1), dim=1) / c.interval
        speed.append((F.smooth_l1_loss(pv / 20., tv / 20., reduction='none').mean((-1, -2)) * w).sum())
        demonstrated = demonstration[b, ti]
        if demonstrated.any():
            distribution = torch.zeros(p.shape[1], device=p.device)
            demonstrated_weights = w[demonstrated] / w[demonstrated].sum()
            distribution.scatter_add_(0, pi[demonstrated], demonstrated_weights)
            imitation.append(-(distribution * F.log_softmax(outputs['imitation_logits'][b].float(), -1)).sum())
        unmatched[b, pi] = False
        usage.scatter_add_(0, pi, torch.ones_like(pi, dtype=p.dtype))
    # Every rank participates even when its local scenes have no positive target.
    # DDP averages gradients, so local numerators need world/global_count scaling.
    match = distributed_mean(torch.stack(regression) if regression else zero[None], len(regression))
    speed_loss = distributed_mean(torch.stack(speed) if speed else zero[None], len(speed))
    imitation_values = torch.stack(imitation) if imitation else (outputs['imitation_logits'].sum() * 0.)[None]
    imitation_loss = distributed_mean(imitation_values, len(imitation))
    xy = torch.cat([torch.zeros_like(p[:, :, :1, :2]), p[..., :2]], -2)
    v = torch.diff(xy, dim=-2) / c.interval
    initial_v = batch['ego'][:, None, None, :2].expand(p.shape[0], p.shape[1], 1, 2).float()
    acceleration = torch.diff(torch.cat([initial_v, v], -2), dim=-2) / c.interval
    yaw_rate = wrap_angle(torch.diff(torch.cat([torch.zeros_like(p[:, :, :1, 2]), p[..., 2]], -1), dim=-1)) / c.interval
    limits = F.relu(v.norm(dim=-1) - c.maximum_speed).square().mean() / 400.
    limits = limits + F.relu(acceleration.norm(dim=-1) - c.maximum_acceleration).square().mean() / 100.
    limits = limits + F.relu(yaw_rate.abs() - c.maximum_yaw_rate).square().mean()
    anchor_decay = max(0., 1. - step / max(1, c.anchor_warmup_steps))
    anchor_cost = F.smooth_l1_loss(p[..., :2] / c.xy_scale, anchors[None, ..., :2].expand_as(p[..., :2]) / c.xy_scale, reduction='none').mean((-1, -2))
    anchor_loss = masked_mean(anchor_cost, unmatched)
    total = match + c.speed_weight * speed_loss + c.limits_weight * limits + c.anchor_weight * anchor_decay * anchor_loss + c.imitation_weight * imitation_loss
    if c.proposal_quality_weight > 0:
        quality_loss = distributed_mean(torch.stack(proposal_quality) if proposal_quality else zero[None], len(proposal_quality))
        total = total + c.proposal_quality_weight * quality_loss
    else:
        quality_loss = zero
    if c.selective_proposal_quality_weight > 0:
        repair_loss = distributed_mean(torch.stack(selective_quality) if selective_quality else zero[None], len(selective_quality))
        total = total + c.selective_proposal_quality_weight * repair_loss
    else:
        repair_loss = zero
    return {'loss':total, 'match':match.detach(), 'matched_speed':speed_loss.detach(), 'limits':limits.detach(), 'anchor':anchor_loss.detach(), 'imitation':imitation_loss.detach(), 'all_proposal_quality':quality_loss.detach(), 'selective_proposal_quality':repair_loss.detach(), 'repaired_queries_local':repair_queries, 'matched_queries':usage.detach(), 'scenes_with_targets':int(mask.any(-1).sum())}


def distributed_mean(values, count=None, return_count=False):
    """Global mean in forward and global-mean gradients after DDP reduction.

    All ranks must call this in the same order, including ranks with zero valid
    labels. The detached correction makes reported losses global as well.
    """
    numerator = values.sum()
    count = values.numel() if count is None else count
    stats = torch.stack([numerator.detach(), torch.as_tensor(count, device=numerator.device, dtype=numerator.dtype).detach()])
    world = 1
    if dist.is_available() and dist.is_initialized():
        world = dist.get_world_size()
        dist.all_reduce(stats)
    scale = world / stats[1].clamp_min(1)
    value = numerator * scale
    result = value + (stats[0] / stats[1].clamp_min(1) - value.detach())
    return (result, stats[1]) if return_count else result


def masked_mean(value, mask, return_count=False):
    # Invalid entries may be NaN in the bank; selection, not multiplication,
    # keeps undefined labels out of the numerator and gradients.
    selected = value[mask] if mask.any() else (value.nan_to_num().sum() * 0.)[None]
    return distributed_mean(selected, mask.sum(), return_count=return_count)


def scorer_loss(outputs, batch, component_weight=.5, risk_weight=.5, rank_weight=.1, rank_epsilon=.02, rank_eta=.5, rank_cap=.2, top_k=8, listwise_weight=0., listwise_temperature=.1, regret_weight=0., selection_temperature=.1, hard_pair_logit_weight=0., soft_bce_weight=0.):
    truth = batch['official_total'].float()
    valid = batch['score_mask'].bool()
    prediction = outputs['scores'].float()
    safe_truth = torch.where(valid, truth, torch.zeros_like(truth))
    total = masked_mean(F.smooth_l1_loss(prediction, safe_truth, reduction='none'), valid)
    components = batch['official_components'].float()
    cmask = batch['component_mask'].bool()
    clogits = outputs['component_logits'].float()
    component_losses, component_counts = [], []
    for j in range(components.shape[-1]):
        label = torch.where(cmask[..., j], components[..., j], torch.zeros_like(components[..., j]))
        # The fixed six-head contract is NC,DAC,DDC,TTC,progress,comfort.
        raw = F.smooth_l1_loss(clogits[..., j].sigmoid(), label, reduction='none') if j == 4 else F.binary_cross_entropy_with_logits(clogits[..., j], label, reduction='none')
        loss, count = masked_mean(raw, cmask[..., j], return_count=True)
        component_losses.append(loss); component_counts.append(count)
    active_components = torch.stack(component_counts).gt(0).to(clogits.dtype)
    comp = (torch.stack(component_losses) * active_components).sum() / active_components.sum().clamp_min(1)
    risks = batch['raw_risks'].float()
    rmask = batch['risk_mask'].bool()
    risk_losses, risk_counts = [], []
    for j in range(risks.shape[-1]):
        label = torch.where(rmask[..., j], risks[..., j], torch.zeros_like(risks[..., j]))
        loss, count = masked_mean(F.binary_cross_entropy_with_logits(outputs['risk_logits'][..., j].float(), label, reduction='none'), rmask[..., j], return_count=True)
        risk_losses.append(loss); risk_counts.append(count)
    active_risks = torch.stack(risk_counts).gt(0).to(prediction.dtype)
    risk = (torch.stack(risk_losses) * active_risks).sum() / active_risks.sum().clamp_min(1)
    gap = safe_truth[:, :, None] - safe_truth[:, None, :]
    pair = valid[:, :, None] & valid[:, None, :] & (gap > rank_epsilon)
    top = ranking_top_region(prediction, valid, top_k, batch.get('ranking_focus_mask'))
    # Focus on the student's deployed proposals; all valid teacher/human
    # candidates remain alternatives and retain their other supervised losses.
    pair = pair & (top[:, :, None] | top[:, None, :])
    margin = rank_eta * gap.clamp(0, rank_cap)
    rank = masked_mean(F.relu(margin - (prediction[:, :, None] - prediction[:, None, :])), pair)
    result = {'loss':total + component_weight * comp + risk_weight * risk + rank_weight * rank, 'total':total.detach(), 'components':comp.detach(), 'risk':risk.detach(), 'ranking':rank.detach(), 'valid_scores':int(valid.sum())}
    if soft_bce_weight > 0:
        # PDMS is a bounded soft target. BCE-with-logits has the same
        # conditional-mean optimum, with a stronger correction for confidently
        # over-scored paths than sigmoid+Huber. This remains score regression.
        soft_bce = masked_mean(F.binary_cross_entropy_with_logits(
                               outputs['score_logits'].float(),safe_truth,reduction='none'),valid)
        result['loss'] = result['loss'] + soft_bce_weight * soft_bce
        result['soft_score_BCE'] = soft_bce.detach()
    if hard_pair_logit_weight > 0:
        # Supervised ordering of already scored coordinates. Near-best paths
        # compete against the model's current topK; future labels never become
        # inference inputs and no gradient passes into the generator.
        positive = valid & (safe_truth >= safe_truth.max(-1, keepdim=True).values-rank_epsilon)
        hard_pair = positive[:, :, None] & top[:, None, :] & pair
        logit = outputs['score_logits'].float()
        raw = F.softplus(-(logit[:, :, None]-logit[:, None, :])) * gap.clamp_min(0).detach()
        hard = masked_mean(raw, hard_pair)
        result['loss'] = result['loss'] + hard_pair_logit_weight * hard
        result['hard_pair_logit'] = hard.detach()
        result['hard_pair_logit_pairs'] = int(hard_pair.sum())
    if listwise_weight > 0:
        if listwise_temperature <= 0:
            raise ValueError('listwise PDMS temperature must be positive')
        # The teacher distribution uses the individually scored final64 paths.
        # High-PDMS alternatives receive most of the probability mass; equal
        # labels give a uniform target rather than an arbitrary winning index.
        target = F.softmax((safe_truth / listwise_temperature).masked_fill(~valid, -1e9), dim=-1).detach()
        log_probability = F.log_softmax(outputs['score_logits'].float().masked_fill(~valid, -1e9), dim=-1)
        listwise = masked_mean(-(target * log_probability).sum(-1), valid.any(-1))
        result['loss'] = result['loss'] + listwise_weight * listwise
        result['listwise'] = listwise.detach()
    if regret_weight > 0:
        if selection_temperature <= 0:
            raise ValueError('supervised selection temperature must be positive')
        # Every candidate already has its own official supervised label. This
        # differentiable selection objective prioritizes avoidable PDMS loss;
        # equally good alternatives have equal value without selecting one GT.
        probability = F.softmax((prediction / selection_temperature).masked_fill(~valid, -1e9), dim=-1)
        expected = (probability * safe_truth).sum(-1)
        regret = masked_mean(safe_truth.max(-1).values - expected, valid.any(-1))
        result['loss'] = result['loss'] + regret_weight * regret
        result['selection_regret'] = regret.detach()
    return result
