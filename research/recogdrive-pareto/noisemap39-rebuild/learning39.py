"""Parameter and gradient counts observed inside formal optimizer updates."""
from collections import Counter

import torch


def component(name):
    if name.startswith("vlm.model.visual"):
        return "vision"
    if name.startswith("vlm.model.projector"):
        return "projector"
    if name.startswith("vlm.lm_head"):
        return "vocabulary_output"
    if name.startswith("vlm."):
        return "language_body"
    if name.startswith("expert."):
        return "action_expert"
    if name.startswith("intent_"):
        return "intent"
    return "other"


def parameter_counts(model):
    model = getattr(model, "module", model)
    trainable, frozen = Counter(), Counter()
    for name, parameter in model.named_parameters():
        (trainable if parameter.requires_grad else frozen)[component(name)] += parameter.numel()
    return dict(trainable_parameters=dict(trainable), frozen_parameters=dict(frozen),
                count_basis="current_requires_grad_in_formal_training", learned_scorer=False)


@torch.no_grad()
def gradient_norms(model):
    """Observe existing, synchronized gradients; no new backward or model call."""
    model = getattr(model, "module", model)
    collected = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad or parameter.grad is None:
            continue
        grad = parameter.grad
        if grad.is_sparse:
            grad = grad.coalesce().values()
        collected.setdefault(component(name), []).append(torch.linalg.vector_norm(grad.float()))
    return {name: float(torch.linalg.vector_norm(torch.stack(values))) for name, values in collected.items()}
