"""Preference interventions. Inputs are four simulator-scored pairs from one training scene."""

import torch


def passes(y):
    return (
        (y[:, 1] == 1)
        & (y[:, 2] == 1)
        & (y[:, 4] == 1)
        & (y[:, 5] == 1)
        & (y[:, 6] >= 0.95)
    )


def relative(a, b, ref):
    # Keep the G1 rule on any recovery. For two admissible outcomes compare them directly.
    def better(y, z):
        return (
            passes(y)
            & (y[:, 6] >= z[:, 6])
            & (y[:, 3] >= z[:, 3] - 0.02)
            & (passes(z) | (y[:, 3] >= ref - 0.02))
            & (y[:, 0] > z[:, 0] + 0.003)
        )

    return better(b, a).float() - better(a, b).float()


def match_count(a, b, ok, strict, seed):
    # Preserve active counts after clipping. Never advance the training random stream.
    plain = (
        (b[:, 0] > a[:, 0] + 0.003).float() - (a[:, 0] > b[:, 0] + 0.003).float()
    ) * ok
    gen = torch.Generator(device="cpu").manual_seed(85139 + int(seed))
    rank = torch.randperm(len(a), generator=gen).to(a.device)
    rank = rank + len(a) * (plain == 0).long()
    picked = rank.argsort().argsort() < strict.abs().sum().long()
    return plain * picked
