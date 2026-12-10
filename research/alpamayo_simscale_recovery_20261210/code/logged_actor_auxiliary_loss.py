"""Training-only observation-aligned actor distance auxiliary objective.

The target is distance to a *recorded* actor, not a collision label or a
candidate-conditioned reaction. Unknown class/time slots must be masked.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


class LoggedActorDistanceHead(nn.Module):
    """Predict three class-specific distances at eight future time steps."""

    def __init__(self, hidden_dim: int, middle_dim: int = 256):
        super().__init__()
        if hidden_dim <= 0 or middle_dim <= 0:
            raise ValueError('invalid dimensions')
        self.net = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, middle_dim),
                                 nn.GELU(), nn.Linear(middle_dim, 8 * 3))

    def forward(self, candidate_hidden):
        if candidate_hidden.ndim != 3:
            raise ValueError('expected candidate hidden [B,K,H]')
        # A predicted log-distance is nonnegative; this head is not deployed.
        logits = self.net(candidate_hidden.float())
        return F.softplus(logits).reshape(*candidate_hidden.shape[:2], 8, 3)


def recorded_actor_distance_loss(predicted_log_distance, target_distance_m, valid):
    """Scene- and observed-class-balanced smooth L1 in log1p(metres).

    Inputs are [B,K,8,3] / [B,K,8,3] / [B,8,3]. A false validity flag
    excludes a whole class/time slot, and must never be treated as zero range
    or a negative example. No unseen-object or visibility semantics are inferred.
    """
    if predicted_log_distance.ndim != 4 or predicted_log_distance.shape[-2:] != (8, 3):
        raise ValueError('prediction must have shape [B,K,8,3]')
    if target_distance_m.shape != predicted_log_distance.shape:
        raise ValueError('target must match prediction')
    b, k = predicted_log_distance.shape[:2]
    if valid.shape != (b, 8, 3) or valid.dtype != torch.bool or k == 0:
        raise ValueError('validity must be bool [B,8,3]')
    mask = valid[:, None, :, :].expand_as(predicted_log_distance)
    target = target_distance_m.float()
    if not torch.isfinite(predicted_log_distance).all():
        raise ValueError('nonfinite prediction')
    if mask.any() and (not torch.isfinite(target[mask]).all() or (target[mask] < 0).any()):
        raise ValueError('invalid observed distances')
    # torch.where before log1p prevents invalid unobserved placeholders from
    # propagating NaNs. Values under false masks are not targets.
    safe_target = torch.where(mask, target, torch.zeros_like(target))
    transformed = torch.log1p(safe_target)
    raw = F.smooth_l1_loss(predicted_log_distance.float(), transformed, reduction='none')
    masked = torch.where(mask, raw, torch.zeros_like(raw))
    # First average candidates and time per scene/class, then average observed
    # classes within a scene and scenes within batch; no dense empty negatives.
    class_sum = masked.sum(dim=(1, 2))
    class_count = mask.sum(dim=(1, 2))
    class_mean = class_sum / class_count.clamp_min(1)
    class_valid = class_count > 0
    scene_mean = (class_mean * class_valid).sum(dim=-1) / class_valid.sum(dim=-1).clamp_min(1)
    scene_valid = class_valid.any(dim=-1)
    loss = (scene_mean * scene_valid).sum() / scene_valid.sum().clamp_min(1)
    return loss / math.log(81.0), {'observed_scenes': int(scene_valid.sum().item()),
                                  'observed_scene_classes': int(class_valid.sum().item()),
                                  'observed_candidate_slots': int(mask.sum().item())}
