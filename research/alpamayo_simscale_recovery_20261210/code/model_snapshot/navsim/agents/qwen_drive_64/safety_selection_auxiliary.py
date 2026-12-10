"""Optional native safety objectives, in addition to full64 supervision."""
import torch
from torch.nn import functional as F

from .v2_supervised_scorer import scene_masked_mean


def safety_selection_auxiliary(output, batch, top_k=8, quality_floor=.9,
                               margin_scale=.5, margin_cap=.2):
    """Learn gate features or correct high-ranked genuinely unsafe candidates.

    Only this extra ranking term mines top predictions. The native total and
    component objectives outside this helper continue to supervise all64.
    """
    labels = batch['v2_component_values'][..., :4].float().detach()
    known = batch['v2_score_mask'].bool()
    component_known = (batch['v2_component_mask'][..., :4].bool()
                       & known[..., None] & torch.isfinite(labels))
    safe_labels = torch.where(component_known, labels, torch.zeros_like(labels))
    bce = scene_masked_mean(F.binary_cross_entropy_with_logits(
        output['v2_component_logits'][..., :4].float(), safe_labels,
        reduction='none'), component_known)
    native_quality = batch['v2_single_frame_total'].float().detach()
    gate_known = component_known.all(-1) & torch.isfinite(native_quality)
    zero_gate = gate_known & (safe_labels==0).any(-1)
    positive = gate_known & (safe_labels>0).all(-1) & (native_quality>=quality_floor)
    scores = output['scores'].float()
    count = min(int(top_k),scores.shape[-1])
    if count<1:
        raise ValueError('a positive safety-ranking focus size is required')
    with torch.no_grad():
        indices = scores.detach().masked_fill(~known,-float('inf')).topk(count,-1).indices
        focus = torch.zeros_like(known).scatter_(-1,indices,True) & known
        negative = zero_gate & focus
        pairs = positive[..., :, None] & negative[..., None, :]
        # A zero multiplicative gate gives a genuine zero native total.
        margin = margin_scale*native_quality.clamp(0,margin_cap)[..., :, None]
        margin = torch.nan_to_num(margin)
    difference = scores[..., :, None]-scores[..., None, :]
    ranking = scene_masked_mean(F.relu(margin-difference),pairs)
    return bce,ranking,dict(
        safety_component_labels=int(component_known.sum()),
        safety_auxiliary_known_candidates=int(gate_known.sum()),
        safety_high_quality_positives=int(positive.sum()),
        safety_focused_zero_gate_candidates=int(negative.sum()),
        safety_ranking_pairs=int(pairs.sum()),
        safety_ranking_scenes=int(pairs.flatten(1).any(-1).sum()),
        safety_auxiliary_targets_detached=True)


def native_conditional_greedy_ranking(output,batch,compatibility,main_count=32,
                                      epsilon=.02,margin_scale=.5,margin_cap=.2):
    """Correct the chosen candidate using its full native conditional utility.

    Native EC columns follow the current previous-frame greedy choice. This
    label construction is detached; no previous sample is read at deployment.
    The target includes progress and comfort instead of prioritizing safety
    independently of their measured tradeoff.
    """
    count=len(compatibility)
    current=slice(main_count,main_count+count)
    previous=slice(main_count+count,main_count+2*count)
    scores=output['scores'][current].float()
    with torch.no_grad():
        previous_choice=output['scores'][previous].detach().argmax(-1)
        ec=compatibility.detach().float().gather(-1,
            previous_choice[:,None,None].expand(count,scores.shape[-1],1)).squeeze(-1)
        endpoints=batch['native_ec_scores'][current].float().detach()
        target=endpoints[:,0]+ec*(endpoints[:,1]-endpoints[:,0])
        previous_known=batch['v2_score_mask'][previous].bool().gather(
            -1,previous_choice[:,None]).squeeze(-1)
        known=(batch['v2_score_mask'][current].bool() & previous_known[:,None]
               & torch.isfinite(target) & torch.isfinite(endpoints).all(1))
        chosen=scores.detach().argmax(-1)
        chosen_known=known.gather(-1,chosen[:,None]).squeeze(-1)
        target=torch.nan_to_num(target)
        chosen_target=target.gather(-1,chosen[:,None])
        advantage=target-chosen_target
        better=known & chosen_known[:,None] & (advantage>epsilon)
        margin=margin_scale*advantage.clamp(0,margin_cap)
        valid_scene=chosen_known & known.any(-1)
        best=target.masked_fill(~known,-float('inf')).max(-1).values
        regret=torch.where(valid_scene,best-chosen_target.squeeze(-1),0.)
    difference=scores-scores.gather(-1,chosen[:,None])
    loss=scene_masked_mean(F.relu(margin-difference),better)
    mean_regret=(regret.sum()/valid_scene.sum().clamp_min(1)).detach()
    return loss,dict(
        conditional_greedy_ranking_pairs=int(better.sum()),
        conditional_greedy_ranking_scenes=int(better.any(-1).sum()),
        conditional_greedy_known_candidates=int(known.sum()),
        conditional_greedy_native_regret=float(mean_regret),
        conditional_greedy_targets_detached=True)
