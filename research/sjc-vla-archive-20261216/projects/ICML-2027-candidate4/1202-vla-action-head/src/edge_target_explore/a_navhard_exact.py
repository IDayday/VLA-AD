"""Replay the delivered NAVSIM-v1 role A on complete native NavHard observations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path

import numpy as np
import torch

from ab_cpu_exact_replay import COMPLETE as EXACT_AB, DELIVERY, TASK
from anchor_explore import read, unchanged, validated_score
from bc_expand import bind
from ensemble_navhard_exact import base_observations, SOURCE, WORKERS
from hug_readout import module
from navhard_after_hug import replay_exact


NAME = 'v1-e25-a33'
ROOT = TASK / 'runtime/edge-target-explore/a-navhard-exact'
LOCK = ROOT / 'frozen.json'


def registration():
    package = read(DELIVERY / 'evidence.json')['roles']['A']
    exact = read(EXACT_AB)['roles']['A']
    if (package['strategy'], package['main_protocol'], exact['strategy'], exact['responsible_protocol']) != (NAME, 'v1', NAME, 'v1'):
        raise ValueError('This is the previously approved role A only')
    for key in ('actor', 'policy'):
        if exact[key] != package[key] or bind(TASK / exact[key]['path']) != exact[key]:
            raise ValueError('The delivered role A CPU actor changed')
    proof = exact['official']['v1']['cpu_exact']
    result = validated_score(TASK / proof['native_receipt'], NAME, exact['prediction']['sha256'], 'v1')
    if result != proof or result['value'] < 94 or not exact['keeps_required_gate']:
        raise ValueError('No admitted same actor official NAVSIM v1 score')
    unchanged(LOCK, {'A_prediction': exact['prediction'], 'A_native_v1': result, 'A_package': bind(DELIVERY/'evidence.json'),
                     'A_exact_CPU': bind(EXACT_AB), 'actor': exact['actor'], 'policy': exact['policy'],
                     'observations': bind(SOURCE), 'inference_batch': 1, 'actor_threads': 1, 'requested': 5912,
                     'native_groups': 225})
    return read(LOCK)


@torch.inference_mode()
def predictions_for_rows(rows):
    torch.set_num_threads(1)
    actor = module('deployed_role_a_in_navhard', DELIVERY / 'predict.py').load_policy('A')
    m, aux = base_observations()
    result = np.empty((len(rows), 8, 3), dtype=np.float32)
    for step in range(0, len(rows), 32):
        ids = rows[step:step+32]
        block = m.gather(ids)
        z, query, state = block['z'], block['query'], torch.from_numpy(aux[ids])
        for n in range(len(ids)):
            result[step+n] = actor(z[n:n+1], query[n:n+1], state[n:n+1]).numpy()[0]
    if not np.isfinite(result).all():
        raise ValueError('Role A produced an invalid physical NavHard command')
    return rows, result


def predict(keys, _poses, _ranking):
    mapped, _ = base_observations()
    raw_order = {token: n for n, token in enumerate(mapped.tokens.tolist())}
    if set(keys) != set(raw_order):
        raise ValueError('Role A needs all original stage one and stage two requests')
    blocks = mapped.coordinates[:, 0]
    batches = [np.flatnonzero(np.isin(blocks, q)) for q in np.array_split(np.unique(blocks), WORKERS)]
    complete = np.full((5912, 8, 3), np.nan, dtype=np.float32)
    context = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=WORKERS, mp_context=context) as pool:
        for rows, out in pool.map(predictions_for_rows, batches):
            complete[rows] = out
    if not np.isfinite(complete).all():
        raise ValueError('An original NavHard request is missing')
    return complete[[raw_order[token] for token in keys]]


def native():
    info = registration()
    replay_exact(NAME, {**info, 'registration': bind(LOCK)}, predict, ROOT)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'native'))
    {'prepare': registration, 'native': native}[parser.parse_args().phase]()
