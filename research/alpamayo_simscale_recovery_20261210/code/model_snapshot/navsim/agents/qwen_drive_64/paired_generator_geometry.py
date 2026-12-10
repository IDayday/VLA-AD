"""Joint multi-target WTA across two observed contexts and compatible teacher pairs."""
from functools import lru_cache

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F

from .losses import distributed_mean, trajectory_distance


@lru_cache(maxsize=4096)
def teacher_packet(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in ('current_target_trajectories',
            'previous_target_trajectories', 'paired_teacher_mask', 'joint_native_quality')}


def batch_paired_targets(pairs, device):
    rows = [teacher_packet(row['label']) for row in pairs]
    return {key: torch.from_numpy(np.stack([row[key] for row in rows])).to(device)
            for key in rows[0]}


def paired_generator_geometry_loss(trajectories, teacher, config):
    """Hungarian-match teacher *pairs*, allowing different source query IDs.

    The model independently outputs64 trajectories for each observation. The
    training-only assignment fits a matched current/previous teacher pair to
    a common learned mode; deployment keeps the ordinary learned scorer.
    """
    count = len(teacher['paired_teacher_mask'])
    if len(trajectories) != 2*count:
        raise ValueError('current rows must precede the paired previous rows')
    current, previous = trajectories[:count].float(), trajectories[count:].float()
    zero = trajectories.float().sum()*0.
    geometry, speed = [], []
    targets = 0
    for index in range(count):
        ids = torch.where(teacher['paired_teacher_mask'][index])[0]
        if not len(ids):
            continue
        c = teacher['current_target_trajectories'][index, ids].float()
        p = teacher['previous_target_trajectories'][index, ids].float()
        quality = teacher['joint_native_quality'][index, ids].float()
        cost = .5*(trajectory_distance(current[index].detach(), c, config)
                   +trajectory_distance(previous[index].detach(), p, config))
        query, target = linear_sum_assignment((cost*quality[None]).cpu().numpy())
        query = torch.as_tensor(query, device=trajectories.device)
        target = torch.as_tensor(target, device=trajectories.device)
        weight = quality[target]/quality[target].sum()
        value = .5*(trajectory_distance(current[index, query], c[target], config).diagonal()
                    +trajectory_distance(previous[index, query], p[target], config).diagonal())
        geometry.append((value*weight).sum())
        terms = []
        for prediction, truth in ((current[index, query], c[target]),
                                  (previous[index, query], p[target])):
            pv = torch.diff(torch.cat([torch.zeros_like(prediction[:, :1, :2]), prediction[..., :2]], 1), dim=1)/config.interval
            tv = torch.diff(torch.cat([torch.zeros_like(truth[:, :1, :2]), truth[..., :2]], 1), dim=1)/config.interval
            terms.append((F.smooth_l1_loss(pv/20., tv/20., reduction='none').mean((-1,-2))*weight).sum())
        speed.append(torch.stack(terms).mean())
        targets += len(target)
    fit = distributed_mean(torch.stack(geometry) if geometry else zero[None], len(geometry))
    velocity = distributed_mean(torch.stack(speed) if speed else zero[None], len(speed))
    return dict(loss=fit+config.speed_weight*velocity, paired_geometry=fit.detach(),
                paired_speed=velocity.detach(), pairs_with_targets=len(geometry),
                paired_targets_matched=targets)
