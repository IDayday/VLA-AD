"""CPU contract check only; does not instantiate M0 or train any model."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m0_generator_trajectory_loss import generator_trajectory_loss


def check():
    # Candidate 0 is exactly correct; candidate 1 is worse. Earlier layers
    # must have no gradient when prev_weight is the released value of zero.
    target = torch.zeros(1, 8, 3)
    early = torch.ones(1, 2, 8, 3, requires_grad=True)
    final = torch.tensor([[[[0.2, 0., 0.]] * 8, [[3., 0., 0.]] * 8]], requires_grad=True)
    unrelated_scorer = torch.nn.Parameter(torch.tensor(2.0))
    actual = generator_trajectory_loss({"proposal_list": [early, final], "pdm_score": unrelated_scorer}, target)
    assert torch.isclose(actual, torch.tensor(0.2))
    actual.backward()
    assert early.grad is not None and torch.count_nonzero(early.grad) == 0
    assert final.grad is not None and torch.count_nonzero(final.grad[0, 0]) == 8
    assert torch.count_nonzero(final.grad[0, 1]) == 0
    assert unrelated_scorer.grad is None
    try:
        generator_trajectory_loss({"proposal_list": [final.detach()]}, torch.full((1, 8, 3), float("nan")))
    except ValueError:
        pass
    else:
        raise AssertionError("nonfinite targets must be rejected")
    print("PASS: trajectory value, proposal routing, previous-stage weight, scorer isolation, nonfinite rejection")


if __name__ == "__main__":
    check()
