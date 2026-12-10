"""Supervised expected native utility on a directed adjacent-frame forest."""
import torch
from torch.nn import functional as F

from .losses import masked_mean


def native_graph_expected_cost(scores, batch, compatibility, edge_to_node_ratio,
                               temperature=.05, main_count=32):
    """Estimate 1-mean(native utility), without symmetrizing a directed EC edge.

    A node first contributes its native no-EC utility. Each directed edge then
    replaces its current node's contribution by its exact EC-conditioned value.
    Uniform node/edge sampling needs the population ratio |E|/|V|. Targets are
    immutable measurements; gradients update the scorer's selection distribution
    at both endpoints, never the frozen generator. The minibatch estimate is not
    an evaluation score and may lie outside [0,1].
    """
    if temperature <= 0 or not 0 <= edge_to_node_ratio <= 1:
        raise ValueError('positive temperature and directed-forest population ratio required')
    truth = batch['v2_single_frame_total'].float()
    known = batch['v2_score_mask'].bool() & torch.isfinite(truth)
    single = torch.where(known, truth, torch.zeros_like(truth))
    probability = F.softmax((scores.float()/temperature).masked_fill(~known, -1e4), -1)
    unary = masked_mean((probability[:main_count]*single[:main_count]).sum(-1),
                        known[:main_count].any(-1))
    count = len(compatibility)
    current = slice(main_count, main_count+count)
    previous = slice(main_count+count, main_count+2*count)
    ec_scores = batch['native_ec_scores'][current].float()
    edge_known = (known[current, :, None] & known[previous, None, :]
                  & torch.isfinite(ec_scores).all(1)[:, :, None])
    ec_scores = torch.nan_to_num(ec_scores)
    conditioned = (ec_scores[:, 0, :, None] + compatibility.float()
                   *(ec_scores[:, 1, :, None]-ec_scores[:, 0, :, None]))
    correction = torch.where(edge_known, conditioned-single[current, :, None],
                             torch.zeros_like(conditioned))
    expected = torch.einsum('bi,bij,bj->b', probability[current], correction,
                            probability[previous])
    valid = edge_known.flatten(1).any(-1)
    delta = masked_mean(expected, valid)
    estimate = unary+edge_to_node_ratio*delta
    return 1.-estimate, estimate.detach(), int(valid.sum())
