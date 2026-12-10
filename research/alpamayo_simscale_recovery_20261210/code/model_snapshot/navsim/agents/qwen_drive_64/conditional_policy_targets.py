"""Fit native conditional utility to measured candidate-pair outcomes."""
import torch
from torch.nn import functional as F

from .v2_supervised_scorer import scene_masked_mean


def conditional_policy_losses(output, batch, compatibility, mode, temperature=.05,
                              main_count=32,loss_type='smooth_l1'):
    """Keep the pair-current supervision mask identical in all three controls.

    Cached parent targets describe the parent's previous-frame choice. The two
    current-policy modes select or average columns of the immutable native
    64x64 EC matrix instead. Target construction is detached: no gradient enters
    previous-frame scores through a target. The separate native graph objective
    still supplies its declared gradient at both endpoints.
    """
    if mode not in ('parent_pair', 'current_argmax', 'current_soft'):
        raise ValueError('unknown conditional policy target control')
    if temperature <= 0:
        raise ValueError('positive policy temperature is required')
    count = len(compatibility)
    current = slice(main_count, main_count+count)
    previous = slice(main_count+count, main_count+2*count)
    with torch.no_grad():
        if mode == 'parent_pair':
            target = batch['v2_conditional_total'][current].float()
            comfort = batch['adjacent_comfort'][current].float()
            known = batch['v2_conditional_mask'][current].bool()
            comfort_known = batch['adjacent_comfort_mask'][current].bool()
            previous_choice = output['scores'][previous].detach().argmax(-1)
        else:
            known_previous = batch['v2_score_mask'][previous].bool()
            logits = (output['scores'][previous].float()/temperature).masked_fill(
                ~known_previous, -1e4)
            previous_choice = logits.argmax(-1)
            if mode == 'current_argmax':
                probabilities = F.one_hot(previous_choice, compatibility.shape[-1]).float()
            else:
                probabilities = logits.softmax(-1)
            valid_edges = torch.isfinite(compatibility).all(-1)
            comfort = torch.einsum('bij,bj->bi',
                torch.nan_to_num(compatibility.float()), probabilities)
            endpoints = batch['native_ec_scores'][current].float()
            known = (batch['v2_score_mask'][current].bool()
                     & known_previous.any(-1)[:, None]
                     & torch.isfinite(endpoints).all(1) & valid_edges)
            comfort_known = known
            target = endpoints[:, 0]+comfort*(endpoints[:, 1]-endpoints[:, 0])
        known = known & torch.isfinite(target)
        comfort_known = comfort_known & torch.isfinite(comfort)
        # Apply one common support even when a native parent conditional
        # packet or an endpoint is absent. No arm gains extra labels merely
        # because its target-construction method can fill a different field.
        common = (batch['v2_conditional_mask'][current].bool()
                  & batch['adjacent_comfort_mask'][current].bool()
                  & batch['v2_score_mask'][current].bool()
                  & batch['v2_score_mask'][previous].bool().any(-1)[:, None]
                  & torch.isfinite(batch['native_ec_scores'][current]).all(1)
                  & torch.isfinite(compatibility).all(-1))
        known = known & common
        comfort_known = comfort_known & common
        target = torch.nan_to_num(target)
        comfort = torch.nan_to_num(comfort)
        parent_target = batch['v2_conditional_total'][current].float()
        common = known & batch['v2_conditional_mask'][current].bool() & torch.isfinite(parent_target)
        shift = (target-parent_target).abs()
    if loss_type == 'smooth_l1':
        raw=F.smooth_l1_loss(output['scores'][current].float(),target,reduction='none')
    elif loss_type == 'soft_bce':
        raw=F.binary_cross_entropy_with_logits(torch.logit(
            output['scores'][current].float().clamp(1e-6,1.-1e-6)),target,reduction='none')
    else:
        raise ValueError('unknown native conditional utility loss')
    regression = scene_masked_mean(raw,known)
    ec = scene_masked_mean(F.binary_cross_entropy_with_logits(
        output['v2_comfort_logits'][current].float(), comfort,
        reduction='none'), comfort_known)
    metadata = dict(conditional_target_mode=mode,
        conditional_target_version='paired_common_native_support_v2',
        conditional_utility_loss_type=loss_type,
        conditional_target_candidates=int(known.sum()),
        conditional_comfort_target_candidates=int(comfort_known.sum()),
        conditional_target_pair_scenes=int(known.any(-1).sum()),
        conditional_target_mean=target[known].mean().detach() if known.any() else
            target.sum().detach()*0.,
        conditional_previous_choice_mean=previous_choice.float().mean().detach(),
        conditional_target_shift_from_parent_mean=(shift[common].mean().detach()
            if common.any() else target.sum().detach()*0.),
        conditional_target_gradients_detached=True)
    return regression, ec, metadata
