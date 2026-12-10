"""Select deployment-candidate hard examples without exposing their source to S."""
import torch


def ranking_top_region(prediction, valid, top_k=8, focus_mask=None):
    """Return predicted top-k among eligible, independently scored candidates.

    The mixed bank marks the student's 64 proposals as eligible. Teachers still
    receive regression/auxiliary losses and can be ranking alternatives.
    """
    if prediction.ndim != 2 or valid.shape != prediction.shape or valid.dtype != torch.bool:
        raise ValueError('ranking scores and boolean validity must be [B,K]')
    if top_k < 1:
        raise ValueError('ranking top_k must be positive')
    if focus_mask is not None and (focus_mask.shape != valid.shape or focus_mask.dtype != torch.bool):
        raise ValueError('ranking focus must be a boolean [B,K] mask')
    eligible = valid if focus_mask is None else valid & focus_mask
    indices = prediction.detach().masked_fill(~eligible, -torch.inf).topk(min(top_k, prediction.shape[1]), -1).indices
    selected = torch.zeros_like(valid)
    selected.scatter_(1, indices, True)
    return selected & eligible
