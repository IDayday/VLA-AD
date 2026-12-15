"""Regenerate both full official NAVTEST predictions through the rollout CPU actor."""

import argparse
import os
from unittest.mock import patch

import numpy as np
import torch

import bc_offset_score
from bc_offset_transfer import ACTOR, NAME, NAV, ONLINE_NAV, model
from bc_expand import array, bind, mapper
from anchor_explore import digest, read, unchanged
from bc_v1_pair_reports import v1_report
from hug_readout import module


@torch.inference_mode()
def export():
    torch.set_num_threads(int(os.environ.get('BC_OFFSET_ONLINE_THREADS', '10')))
    old = read(NAV / 'forecasts.json')['strategies']
    tokens = array('TEST', 'token').astype(str)
    aux = array('TEST', 'aux')
    observations = mapper('TEST')
    loader = module('edge_offset_online', ACTOR)
    configs = {arm: model(arm)[1] for arm in NAME}
    actors = {arm: loader.load_policy(config) for arm, config in configs.items()}
    forecasts = {arm: np.empty((len(tokens), 8, 3), np.float32) for arm in NAME}
    done = np.zeros(len(tokens), dtype=bool)
    for block in np.unique(observations.coordinates[:, 0]):
        rows = np.flatnonzero(observations.coordinates[:, 0] == block)
        for start in range(0, len(rows), 32):
            ids = rows[start:start+32]
            data = observations.gather(ids)
            state = torch.from_numpy(aux[ids])
            for arm, actor in actors.items():
                forecasts[arm][ids] = actor(data['z'], data['query'], state).numpy()
            done[ids] = True
    if len(set(tokens)) != 12146 or not done.all() or any(not np.isfinite(x).all() for x in forecasts.values()):
        raise ValueError('Incomplete physical replay through the exact closed-loop actor')
    release = {}
    for arm, result in forecasts.items():
        prior = NAV / (arm + '.json')
        if (bind(configs[arm]), bind(ACTOR), bind(prior), observations.plan_sha) != (
            old[arm]['policy'], old[arm]['actor'], old[arm]['prediction'], old[arm]['causal_observations'],
        ):
            raise ValueError('Source weights, actor, or canonical held observations diverged')
        saved = read(prior)
        earlier = np.asarray([saved[token] for token in tokens], dtype=np.float32)
        errors = result - earlier
        now = ONLINE_NAV / (arm + '.json')
        unchanged(now, dict(zip(tokens.tolist(), result.tolist(), strict=True)))
        release[arm] = {**old[arm], 'prediction': bind(now), 'prior_prediction': bind(prior),
            'max_position_m': float(np.linalg.norm(errors[..., :2], axis=-1).max()),
            'max_heading_rad': float(np.abs(errors[..., 2]).max()),
            'rows_position_diff_over_1cm': int((np.linalg.norm(errors[..., :2], axis=-1).max(axis=1) > .01).sum()),
            'rows_position_diff_over_half_m': int((np.linalg.norm(errors[..., :2], axis=-1).max(axis=1) > .5).sum())}
    unchanged(ONLINE_NAV / 'forecasts.json', {'strategies': release, 'rows': len(tokens),
              'actor': digest(ACTOR), 'executable_backend': 'CPU, shared with original HUG plugin'})
    print(release, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase', choices=('export', 'v1', 'v2'))
    phase = cli.parse_args().phase
    if phase == 'export':
        export()
    else:
        with patch.object(bc_offset_score, 'HOME', ONLINE_NAV):
            if phase == 'v1':
                v1_report('paired-offset')
            else:
                bc_offset_score.native('v2')
