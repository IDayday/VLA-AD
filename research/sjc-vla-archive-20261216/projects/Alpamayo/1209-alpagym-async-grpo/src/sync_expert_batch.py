"""Evaluate several exact-version action decisions per synchronous replay forward."""

import torch

from expert_batch import expert_batch_steps
from policies import expert_replay
from replay_objective import compute_ppo_surrogate


def train_expert_batches(module, assigned, before, version, count, width, acc, extreme):
    for start in range(0, len(assigned), width):
        selected = assigned[start:start + width]
        records = [torch.load(path, weights_only=True, map_location='cpu') for path, _ in selected]
        if any(row['signature'] != before or row['version'] != version for row in records):
            raise ValueError('Off-policy replay')
        old = torch.cat([row['old'] for row in records]).cuda().float()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            if len(records) == 1:
                lp = expert_replay(module, records[0])
            else:
                lp = expert_batch_steps(module, records)[0].mean(0)
        if lp.shape != old.shape or not torch.isfinite(lp).all():
            raise ValueError('Invalid replay scores')
        adv = torch.tensor([value for _, value in selected], device=old.device, dtype=old.dtype)
        adv = adv.reshape([-1] + [1] * (old.ndim - 1)).expand_as(old)
        loss, ratio = compute_ppo_surrogate(lp, old, adv, .2, .2, torch.zeros_like(old, dtype=torch.bool))
        (loss * (len(records) / count)).backward()
        delta = (lp.detach() - old).abs()
        acc += torch.stack((delta.sum(), delta.new_tensor(delta.numel()),
                            ((ratio.detach() - 1).abs() > .2).sum(), ratio.detach().sum(),
                            loss.detach() * len(records),
                            delta.new_tensor(sum(bool(row.get('forced_anchor')) for row in records)),
                            delta.new_zeros(()))).double()
        extreme = torch.maximum(extreme, delta.max())
    return acc, extreme
