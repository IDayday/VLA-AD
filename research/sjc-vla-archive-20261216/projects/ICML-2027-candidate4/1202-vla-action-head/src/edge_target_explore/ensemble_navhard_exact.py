"""Score the HUG-qualified six-proposal actor on the complete native NavHard benchmark."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path

import numpy as np
import torch

from anchor_explore import PACKAGE, TASK, digest, read, unchanged, validated_score
from bc_expand import bind
from ensemble_hug import ACTOR, ENTRY, NAME, model
from hug_readout import module
from hug_search import CONTROLLER, RUNTIME
from navhard_after_hug import replay_exact


HOME = TASK / 'runtime/edge-target-explore/ensemble-navhard-exact'
NAV = TASK / 'runtime/edge-external/proposal-ensemble-exact-cpu/official/TEST/service-exact-complete.json'
HUG = RUNTIME / NAME / 'full/complete.json'
SOURCE = TASK / 'runtime/edge-full-controls/benchmark-v1/NAVHARD/sft-g2/input-binding.json'
LOCK = HOME / 'frozen.json'
WORKERS = 10


def exact_actor():
    torch.set_num_threads(1)
    weights = Path(read(ENTRY)['weights'])
    return module('native_hug_qualified_ensemble', ACTOR).load_policy(weights)


def registration():
    _, policy = model(NAME)
    actor = read(ENTRY)
    result = read(HUG)
    protocol = HUG.with_name('protocol.json')
    if ((result['controller'], result['scenes'], result['reconstructions'], result['devices']) != (CONTROLLER, 436, 81, 16)
            or result['scores']['hdscore'] < .45 or result['protocol_sha256'] != digest(protocol)
            or read(protocol)['models'][NAME] != actor):
        raise ValueError('No accepted full HUG score reaching the target from this exact actor')
    nav = read(NAV)
    predicted = TASK / nav['exact_forecast']['path']
    if (not nav['B_native_v2_qualified'] or nav['original_policy'] != bind(ENTRY)
            or nav['exact_forecast'] != bind(predicted) or (nav['frames'], nav['recordings']) != (12146, 44)):
        raise ValueError('No complete same deployed actor native NAVTEST B identity')
    formal = {}
    for version in ('v1', 'v2'):
        native = nav['native'][version]['official']
        path = TASK / native['path']
        if bind(path) != native:
            raise ValueError('The exact online NAVTEST receipt changed')
        formal[version] = validated_score(path, NAME, digest(predicted), version)
        if formal[version]['value'] != nav['native'][version]['service_score']:
            raise ValueError('Original official score and identity differ')
    if formal['v2']['value'] < 92:
        raise ValueError('Only the real HUG-qualified B advances to native NavHard')
    fixture = PACKAGE / 'example-features.npz'
    with np.load(fixture, allow_pickle=False) as f:
        tokens = f['tokens'].tolist()
        data = [torch.from_numpy(f[k]) for k in ('z', 'query', 'aux')]
    fn = exact_actor()
    reference = read(predicted)
    actual = torch.cat([fn(*(n[i:i+1] for n in data)) for i in range(len(tokens))]).numpy()
    error = float(np.abs(actual - np.asarray([reference[token] for token in tokens], dtype=np.float32)).max())
    if actual.shape != (8, 8, 3) or error > 1e-5:
        raise ValueError('This real online singleton actor is not the one evaluated on full NAVTEST')
    unchanged(LOCK, {'policy': bind(policy), 'entry': bind(ENTRY), 'actor': bind(ACTOR), 'HUG': bind(HUG),
                     'HUG_protocol': bind(protocol), 'HUG_HD': result['scores']['hdscore'], 'NAV': bind(NAV),
                     'protocols': formal, 'forecast': bind(predicted), 'cpu_parity': {'frames': 8, 'max_abs': error},
                     'observations': bind(SOURCE), 'inference_batch': 1, 'actor_threads': 1, 'requested': 5912,
                     'native_groups': 225})
    return read(LOCK)


def base_observations():
    from physical_eval import get_observation_for_tie

    m, aux, receipt, rows = get_observation_for_tie('NAVHARD')
    if (receipt != digest(SOURCE) or len(set(m.tokens)) != 5912 or aux.shape != (5912, 24)
            or not np.array_equal(rows, np.arange(5912))):
        raise ValueError('Changed original causal NavHard feature binding')
    return m, aux


@torch.inference_mode()
def predict_slice(rows):
    m, aux = base_observations()
    actor = exact_actor()
    output = np.empty((len(rows), 8, 3), dtype=np.float32)
    for start in range(0, len(rows), 32):
        ids = rows[start:start+32]
        input_ = m.gather(ids)
        z, q, state = input_['z'], input_['query'], torch.from_numpy(aux[ids])
        for j in range(len(ids)):
            output[start+j] = actor(z[j:j+1], q[j:j+1], state[j:j+1]).numpy()[0]
    if not np.isfinite(output).all():
        raise ValueError('The episode actor must emit every future trajectory')
    return rows, output


def predict(keys, _poses, _ranking):
    m, _ = base_observations()
    lookup = {k: i for i, k in enumerate(m.tokens.tolist())}
    if set(keys) != set(lookup):
        raise ValueError('All stage-one and stage-two NavHard physical commands need exact input matching')
    order = np.asarray([lookup[token] for token in keys])
    blocks = m.coordinates[:, 0]
    partitions = [np.flatnonzero(np.isin(blocks, x)) for x in np.array_split(np.unique(blocks), WORKERS)]
    predicted = np.full((len(keys), 8, 3), np.nan, dtype=np.float32)
    context = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=WORKERS, mp_context=context) as workers:
        for rows, plans in workers.map(predict_slice, partitions):
            predicted[rows] = plans
    if not np.isfinite(predicted).all():
        raise ValueError('Incomplete official population')
    return predicted[order]


def native():
    signed = registration()
    replay_exact(NAME, {**signed, 'registration': bind(LOCK)}, predict, HOME)


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('phase', choices=('prepare', 'native'))
    {'prepare':registration,'native':native}[args.parse_args().phase]()
