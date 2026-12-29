"""Multi-intent SFT exposure and actual-reward policy gradients, without a ranker.

The intent policy predicts a categorical action, never a trajectory score.
Witness sets are offline supervision / training proposal information only.
They are not inference masks and their absence is not proof of infeasibility.
"""
import torch
import torch.nn.functional as F


def proposal(policy_probabilities, witnesses, *, uniform_mass=.25, witness_mass=.5):
    """Retain full support and witness exposure even if the current actor collapses.

Probability is recorded at sampling and held fixed during all update passes.
Proposal masses are R39 design parameters, not inherited from DIAL.
"""
    if min(uniform_mass, witness_mass) < 0 or uniform_mass + witness_mass > 1 or uniform_mass == 0:
        raise ValueError("Use positive uniform mass and nonnegative mixture probabilities.")
    uniform = torch.ones_like(policy_probabilities) / policy_probabilities.shape[-1]
    seen = witnesses.to(policy_probabilities.dtype)
    count = seen.sum(-1, keepdim=True)
    seen = torch.where(count > 0, seen / count.clamp_min(1), uniform)
    return (uniform_mass * uniform + witness_mass * seen +
            (1 - uniform_mass - witness_mass) * policy_probabilities.detach()).detach()


def draw_requests(probabilities, count, generator):
    request = torch.multinomial(probabilities, count, replacement=True, generator=generator)
    return request, probabilities.gather(-1, request)


def actor_objective(current_logits, old_logits, requests, proposal_probability, advantage, clip):
    """Categorical PPO with old-policy/proposal correction, using true rollout PDMS.

Changing the exploration distribution without this factor would optimize its
frequency rather than the actor's expected deployment reward. No advantage
standard deviation depends on the current request's outcomes.
"""
    logp = current_logits.float().log_softmax(-1).gather(-1, requests)
    old_logp = old_logits.detach().float().log_softmax(-1).gather(-1, requests)
    correction = (old_logp.exp() / proposal_probability).detach()
    ratio = (logp - old_logp).exp()
    fixed = advantage.detach()
    objective = torch.minimum(ratio * fixed, ratio.clamp(1 - clip, 1 + clip) * fixed)
    return (correction * objective).mean(), correction


def scene_exposure(group_labels, gt_mask):
    """Weights for one scene's GT + reviewed candidate set.

Half exposure is GT, half is uniform-over-known-groups then within group.
No candidate scores enter these weights; empty sets fall back to the GT.
Call once per scene, then average scenes so pool size never sets scene weight.
"""
    weights = torch.zeros_like(group_labels, dtype=torch.float32)
    alternatives = ~gt_mask
    n_gt = gt_mask.sum()
    groups = torch.unique(group_labels[alternatives])
    if n_gt:
        weights[gt_mask] = (.5 if len(groups) else 1.) / n_gt
    if len(groups):
        mass = .5 if n_gt else 1.
        for group in groups:
            mask = alternatives & (group_labels == group)
            weights[mask] = mass / len(groups) / mask.sum()
    return weights


def conditional_margin(correct_prediction, wrong_prediction, target, incompatible, margin):
    """Same noisy action and time; only the requested intent is changed.

Known incompatible, independently grounded labels are required. Different
noisy inputs would confound observation of the intent-conditioning effect.
This is a conditional SFT loss, not a learned reward or deployment score.
"""
    right = (correct_prediction.float() - target.float()).square().flatten(1).mean(1)
    wrong = (wrong_prediction.float() - target.float()).square().flatten(1).mean(1)
    mask = incompatible.to(right.dtype)
    return (F.relu(margin + right - wrong) * mask).sum() / mask.sum().clamp_min(1)
