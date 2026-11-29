"""M0 trajectory-only loss for a possible future generator-first pilot.

This is not the upstream EpisodeDriveLoss: it intentionally excludes its
unconditional simulator-score call and every scorer/safety loss. Inputs must
come from an independently validated, training-split-only trajectory dataset.
"""

import torch


def generator_trajectory_loss(predictions, target, *, prev_weight=0.0,
                              inter_weight=0.0, trajectory_weight=1.0):
    proposals = predictions["proposal_list"]
    if not proposals or target.ndim != 3 or target.shape[-1] != 3:
        raise ValueError("expected nonempty proposals and target [B,T,3]")
    if not torch.isfinite(target).all():
        raise ValueError("target must be finite")
    loss = target.new_zeros(())
    for candidate in proposals:
        if candidate.ndim != 4 or candidate.shape[0] != target.shape[0] or candidate.shape[2:] != target.shape[1:] or candidate.shape[1] < 2:
            raise ValueError("expected proposals [B,N,T,3] with N >= 2")
        if not torch.isfinite(candidate).all():
            raise ValueError("proposals must be finite")
        min_loss = torch.linalg.vector_norm(candidate - target[:, None], ord=1, dim=-1).mean(-1).amin(1).mean()
        if inter_weight:
            dist = torch.linalg.vector_norm(candidate[:, :, None] - candidate[:, None], ord=1, dim=-1).mean(-1)
            dist = dist + (dist == 0)
            inter_loss = -dist.amin(1).amin(1).mean()
        else:
            inter_loss = candidate.new_zeros(())
        loss = prev_weight * loss + min_loss + inter_weight * inter_loss
    return trajectory_weight * loss
