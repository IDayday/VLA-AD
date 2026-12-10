"""Scene-conditioned V2 supervision on the raw parent's native 64 candidates."""
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from .losses import masked_mean, scorer_loss


SCHEMA = 'qwendrive64_v2_supervised_scorer_inference_v1'
SELECTORS = ('v1', 'v2_single_frame', 'v2_temporal', 'v2_factorized',
             'v2_metric_factorized')


def metric_factorized_scores(component_logits, comfort_logits):
    """Predict V2 utility from learned metrics, without simulator inputs.

    Components are NC,DAC,DDC,TLC,progress,TTC,lane,history comfort.
    EC is a prediction from the current supplied observations, as in the
    existing stateless factorized scorer. Native label masks stay in losses.
    """
    components = component_logits.float().sigmoid()
    gate = components[..., :4].prod(-1)
    quality = (5.*components[..., 4]+5.*components[..., 5]
               +2.*components[..., 6]+2.*components[..., 7])
    single = gate*quality/14.
    conditional = gate*(quality+2.*comfort_logits.float().sigmoid())/16.
    return single, conditional


class V2SupervisedScorerHeads(nn.Module):
    def __init__(self, base, selector='v1'):
        super().__init__()
        if selector not in SELECTORS:
            raise ValueError('unknown supervised scorer objective')
        self.base = base
        self.selector = selector
        self.v2_single_head = deepcopy(base.heads.total_head)
        self.v2_temporal_head = deepcopy(base.heads.total_head)
        self.v2_component_head = nn.Linear(base.config.hidden_dim, 8)
        self.v2_comfort_head = nn.Linear(base.config.hidden_dim, 1)
        with torch.no_grad():
            self.v2_component_head.weight.zero_()
            self.v2_component_head.bias.fill_(2.944439)
            # V1: NC,DAC,DDC,TTC,progress,comfort.
            # V2: NC,DAC,DDC,TLC,progress,TTC,lane,history comfort.
            for new, old in ((0, 0), (1, 1), (2, 2), (4, 4), (5, 3), (7, 5)):
                self.v2_component_head.weight[new].copy_(base.heads.component_head.weight[old])
                self.v2_component_head.bias[new].copy_(base.heads.component_head.bias[old])
            self.v2_comfort_head.weight.zero_()
            self.v2_comfort_head.bias.zero_()

    @property
    def config(self):
        return self.base.config

    def configuration(self):
        return self.base.configuration()

    def set_scorer_training(self, use_v2=True):
        self.base.set_scorer_training()
        for module in (self.v2_single_head, self.v2_temporal_head,
                       self.v2_component_head, self.v2_comfort_head):
            module.train().requires_grad_(use_v2)
        if self.selector == 'v2_metric_factorized':
            self.v2_single_head.requires_grad_(False)

    def generate(self, batch):
        return self.base.generate(batch)

    def score_trajectories(self, batch, trajectories, return_hidden=False):
        if (hasattr(self.base,'generator_projection') and self.base.mode!='base'
                and 'generator_hidden' not in batch):
            with torch.no_grad():
                generated=self.base.generate(batch)
            batch=dict(batch,generator_hidden=generated['generator_hidden'])
        result = self.base.score_trajectories(batch, trajectories, return_hidden=True)
        hidden = self.base.heads.scorer_norm(result.pop('coarse_hidden'))
        result['v1_scores'] = result['scores']
        result['v1_score_logits'] = result['score_logits']
        with torch.autocast(hidden.device.type, enabled=False):
            hidden = hidden.float()
            result['v2_single_logits'] = self.v2_single_head(hidden).squeeze(-1)
            result['v2_temporal_logits'] = self.v2_temporal_head(hidden).squeeze(-1)
            result['v2_component_logits'] = self.v2_component_head(hidden)
            comfort_hidden = (hidden.detach() if
                getattr(self, 'comfort_stop_shared_gradient', False) else hidden)
            result['v2_comfort_logits'] = self.v2_comfort_head(comfort_hidden).squeeze(-1)
        if self.selector == 'v2_factorized':
            safety = result['v2_component_logits'][..., :4].sigmoid().prod(-1)
            result['scores'] = (14.*result['v2_single_logits'].sigmoid()
                                +2.*safety*result['v2_comfort_logits'].sigmoid())/16.
            result['score_logits'] = torch.logit(result['scores'].clamp(1e-6,1.-1e-6))
        elif self.selector == 'v2_metric_factorized':
            single, result['scores'] = metric_factorized_scores(
                result['v2_component_logits'], result['v2_comfort_logits'])
            # Keep the existing single-frame loss on the deployed metric
            # readout. The legacy scalar head remains only for compatibility.
            result['v2_single_logits'] = torch.logit(single.clamp(1e-6,1.-1e-6))
            result['score_logits'] = torch.logit(result['scores'].clamp(1e-6,1.-1e-6))
        elif self.selector != 'v1':
            key = 'v2_single_logits' if self.selector == 'v2_single_frame' else 'v2_temporal_logits'
            result['score_logits'] = result[key]
            result['scores'] = result[key].sigmoid()
        if return_hidden:
            result['v2_hidden'] = hidden
        return result

    def forward(self, batch, selection='scorer'):
        if selection == 'imitation':
            return self.base(batch, selection=selection)
        if selection != 'scorer':
            raise ValueError('unknown trajectory selector')
        output = ({'trajectories': batch['candidate_trajectories'].detach()}
                  if 'candidate_trajectories' in batch else self.generate(batch))
        if 'generator_hidden' in output:
            batch=dict(batch,generator_hidden=output.pop('generator_hidden'))
        output.update(self.score_trajectories(batch, output['trajectories']))
        index = output['scores'].argmax(-1)
        output['selected_index'] = index
        output['trajectory'] = output['trajectories'][torch.arange(len(index), device=index.device), index]
        return output


def scene_masked_mean(value, mask):
    """Equal scene weight even when one scene has8 labels and another64."""
    value, mask = value.flatten(1), mask.flatten(1)
    count = mask.sum(-1)
    means = torch.where(mask, value, torch.zeros_like(value)).sum(-1)/count.clamp_min(1)
    return masked_mean(means, count > 0)


def native_single_frame_selection_regret(logits, batch, temperature=.05):
    """Supervise selection using native single-frame labels on every known query."""
    if temperature<=0:
        raise ValueError('selection temperature must be positive')
    truth=batch['v2_single_frame_total'].float()
    known=batch['v2_score_mask'].bool() & torch.isfinite(truth)
    target=torch.where(known,truth,torch.zeros_like(truth))
    probability=F.softmax((logits.float().sigmoid()/temperature).masked_fill(~known,-1e4),-1)
    expected=(probability*target).sum(-1)
    regret=target.max(-1).values-expected
    valid=known.any(-1)
    return masked_mean(regret,valid),masked_mean(expected.detach(),valid),int(valid.sum())


def native_conditional_listwise_kl(scores, batch, label_temperature=.05,
                                  prediction_temperature=.05):
    """Learn all known candidate preferences from native conditional utility."""
    if label_temperature<=0 or prediction_temperature<=0:
        raise ValueError('listwise temperatures must be positive')
    truth=batch['v2_conditional_total'].float()
    known=batch['v2_conditional_mask'].bool() & torch.isfinite(truth)
    target_logits=(torch.nan_to_num(truth)/label_temperature).masked_fill(~known,-1e4)
    target=target_logits.softmax(-1)*known
    target=(target/target.sum(-1,keepdim=True).clamp_min(1e-12)).detach()
    prediction=F.log_softmax((scores.float()/prediction_temperature).masked_fill(~known,-1e4),-1)
    per_scene=F.kl_div(prediction,target,reduction='none').sum(-1)
    valid=known.sum(-1)>1
    return scene_masked_mean(per_scene[:,None],valid[:,None]),int(valid.sum()),int(known[valid].sum())


def balanced_pair_selection_regret(scores, batch, compatibility, temperature=.05):
    """Supervised regret for the true quality/comfort utility of known pairs.

    This balanced local surrogate uses the two scenes' measured single-frame
    V2 values and their native EC label. It is not an official benchmark score.
    Unknown single-frame values stay out of both softmaxes; they are never
    assigned a negative label.
    """
    count = len(compatibility)
    a, b = slice(32, 32+count), slice(32+count, 32+2*count)
    valid = batch['v2_score_mask'].bool() & batch['v2_component_mask'][..., :4].bool().all(-1)
    known = valid[a, :, None] & valid[b, None, :]
    single = torch.nan_to_num(batch['v2_single_frame_total'].float())
    safety = torch.nan_to_num(batch['v2_component_values'][..., :4].float()).prod(-1)
    utility = (14.*(single[a, :, None]+single[b, None, :])
               +2.*compatibility.float()*(safety[a, :, None]+safety[b, None, :]))/32.
    utility = torch.where(known, utility, torch.zeros_like(utility))
    pa = F.softmax((scores[a].float()/temperature).masked_fill(~valid[a], -1e4), -1)
    pb = F.softmax((scores[b].float()/temperature).masked_fill(~valid[b], -1e4), -1)
    expected = torch.einsum('bi,bij,bj->b', pa, utility, pb)
    complete = known.flatten(1).any(-1)
    best = utility.flatten(1).max(-1).values
    loss = masked_mean(best-expected, complete)
    return loss, masked_mean(expected.detach(), complete), int(complete.sum())


def robust_v1_upper_bound(scores, batch):
    """min(V1,V2) cannot exceed a genuinely known V1 value, even if V2 is missing."""
    known = batch['score_mask'].bool()
    target = torch.where(known, batch['official_total'].float(), 1.)
    return scene_masked_mean(F.relu(scores.float()-target).square(), known)


def supervised_v2_loss(output, batch, v1_weights, weights, single_objective='native_v2',
                       robust_v1_upper_bound_weight=0., v1_auxiliary_weight=1.,
                       single_loss_type='smooth_l1'):
    if v1_auxiliary_weight:
        original = dict(output, scores=output['v1_scores'], score_logits=output['v1_score_logits'])
        result = scorer_loss(original, batch, **v1_weights)
        result['loss'] = result['loss']*v1_auxiliary_weight
    else:
        zero_v1 = sum(output[key].sum()*0. for key in
                      ('v1_scores','v1_score_logits','component_logits','risk_logits'))
        result = dict(loss=zero_v1, total=zero_v1.detach(), components=zero_v1.detach(),
                      risk=zero_v1.detach(), ranking=zero_v1.detach())
    zero = output['scores'].sum()*0.
    if not any(weights.values()) and not robust_v1_upper_bound_weight:
        return result
    valid = batch['v2_score_mask'].bool()
    single_target = torch.where(valid, batch['v2_single_frame_total'].float(), 0.)
    if single_objective == 'minimum_v1_v2':
        valid = valid & batch['score_mask'].bool()
        single_target = torch.where(valid,
            torch.minimum(batch['v2_single_frame_total'].float(), batch['official_total'].float()), 0.)
    elif single_objective != 'native_v2':
        raise ValueError('unknown supervised single-frame utility objective')
    if single_loss_type == 'smooth_l1':
        single_raw=F.smooth_l1_loss(output['v2_single_logits'].sigmoid(),
                                  single_target,reduction='none')
    elif single_loss_type == 'soft_bce':
        single_raw=F.binary_cross_entropy_with_logits(
            output['v2_single_logits'].float(),single_target,reduction='none')
    else:
        raise ValueError('unknown native single-frame total loss')
    single = scene_masked_mean(single_raw,valid)
    cmask = batch['v2_component_mask'].bool()
    component_target = torch.where(cmask, batch['v2_component_values'].float(), 0.)
    component_logits = output['v2_component_logits'].float()
    terms = []
    for j in range(8):
        raw = (F.smooth_l1_loss(component_logits[..., j].sigmoid(), component_target[..., j], reduction='none')
               if j == 4 else F.binary_cross_entropy_with_logits(
                   component_logits[..., j], component_target[..., j], reduction='none'))
        terms.append(scene_masked_mean(raw, cmask[..., j]))
    components = torch.stack(terms).mean()
    complete_mask = batch['v2_conditional_mask'].bool()
    complete_target = torch.where(complete_mask, batch['v2_conditional_total'].float(), 0.)
    complete = scene_masked_mean(F.smooth_l1_loss(output['v2_temporal_logits'].sigmoid(),
                                           complete_target, reduction='none'), complete_mask)
    ec_mask = batch['adjacent_comfort_mask'].bool()
    ec_target = torch.where(ec_mask, batch['adjacent_comfort'].float(), 0.)
    comfort = scene_masked_mean(F.binary_cross_entropy_with_logits(
                          output['v2_comfort_logits'].float(), ec_target, reduction='none'), ec_mask)
    if weights.get('ranking', 0.) > 0:
        temporal = weights.get('conditional_total', 0.) > 0
        truth, known = ((complete_target, complete_mask) if temporal else (single_target, valid))
        prediction = (output['v2_temporal_logits'] if temporal else output['v2_single_logits']).sigmoid()
        gap = truth[:, :, None]-truth[:, None, :]
        pair = known[:, :, None] & known[:, None, :] & (gap > .02)
        rank = scene_masked_mean(F.relu(.5*gap.clamp(0, .2)
                           -(prediction[:, :, None]-prediction[:, None, :])), pair)
    else:
        rank = zero
    losses = dict(single_total=single, components=components,
                  conditional_total=complete, comfort=comfort, ranking=rank)
    result['loss'] = result['loss']+sum(weights.get(key, 0.)*loss for key, loss in losses.items())
    if robust_v1_upper_bound_weight:
        if single_objective != 'minimum_v1_v2':
            raise ValueError('the V1 upper bound applies to the learned minimum utility')
        bound = robust_v1_upper_bound(output['v2_single_logits'].sigmoid(), batch)
        result['loss'] = result['loss']+robust_v1_upper_bound_weight*bound
        result['robust_V1_upper_bound'] = bound.detach()
    result.update({'v2_'+key: value.detach() for key, value in losses.items()})
    result.update(v2_known_candidates=int(valid.sum()),
                  v2_conditional_known_candidates=int(complete_mask.sum()),
                  adjacent_comfort_known_candidates=int(ec_mask.sum()))
    return result
