"""False-safe loss for the currently selected candidate's safety metrics."""
import torch
from torch.nn import functional as F

def selected_false_safe_loss(scores, component_logits, component_targets):
    if scores.ndim != 2 or component_logits.shape != component_targets.shape or component_logits.shape[:2] != scores.shape or component_logits.shape[-1] != 8:
        raise ValueError('expected scores [B,K] and aligned component tensors [B,K,8]')
    index = scores.detach().argmax(-1)
    batch_index = torch.arange(index.shape[0], device=index.device)
    selected_logits = component_logits.float()[batch_index, index][:, (0, 1, 2, 3, 5, 6)]
    selected_truth = component_targets.float()[batch_index, index][:, (0, 1, 2, 3, 5, 6)]
    false_safe = (selected_truth < .999) & (selected_logits.detach() >= 0.)
    return (F.softplus(selected_logits) * (1. - selected_truth) * false_safe).sum(-1).mean()
