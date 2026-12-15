"""Pure deterministic epoch sampler and continuously resumable schedules."""
import math
import numpy as np


def epoch_batches(cfg, data, epoch):
    rng = np.random.default_rng(cfg['seed'] + epoch * 100003)
    real, B = data['real'], cfg['global_batch']
    order, cursor = rng.permutation(len(real)), 0
    for _ in range(cfg['updates_per_epoch']):
        hard = B // 2 if cfg['sampling'] == 'H50' else 0
        batch = []
        for _ in range(B - hard):
            # Padding repeats the deterministic epoch's first entries, not a new shuffle.
            index = int(order[cursor % len(real)])
            batch.append(dict(real[index], sampling_origin='NAT', epoch_padding=cursor >= len(real)))
            cursor += 1
        batch += [dict(real[int(i)], sampling_origin='HARD', epoch_padding=False) for i in rng.choice(data['hard_offsets'], hard, replace=True)]
        yield [batch[int(i)] for i in rng.permutation(B)]


def lr_factor(cfg, global_update):
    U = cfg['updates_per_epoch']
    if cfg['kind'] == 'GRPO':
        # Same epoch-wise values as official WarmupCosLR, E1 uses last_epoch=0.
        return .5 * (1 + math.cos(math.pi * (global_update // U) / 10))
    if global_update < U:
        return (global_update + 1) / U
    if global_update < 20 * U:
        t = (global_update + 1 - U) / (19 * U)
        return .1 + .9 * .5 * (1 + math.cos(math.pi * t))
    t = (global_update + 1 - 20 * U) / (10 * U)
    return .05 + .05 * .5 * (1 + math.cos(math.pi * min(t, 1)))
