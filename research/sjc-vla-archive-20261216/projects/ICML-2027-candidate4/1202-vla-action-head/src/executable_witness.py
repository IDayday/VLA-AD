"""Materialize and replay candidate last-layer parameters on a fixed TRAIN scene."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import hashlib
import json
import multiprocessing
from pathlib import Path
from time import monotonic
from uuid import uuid4

import numpy as np
import torch

from adaptive_metric_data import MENU, embed, load_design
from executable_witness_search import high_candidates, loss_candidates, motion, readout_for, readout_inputs, replay
from features_data import TASK
from features_pack import sha
from smooth_choice_physical import ACTORS, BIAS, load_actors, load_corpus, observations
from smooth_choice_solve import LOSSES, select_hard_indices


ROOT = TASK / 'runtime/executable-witness'
CONTRACT = TASK / 'research/executable-witness-contract.md'
LOCK = TASK / 'records/executable-witness-lock.json'
SHA_FILES = (Path(__file__), TASK/'src/executable_witness_search.py', TASK/'src/smooth_choice_physical.py',
             TASK/'src/smooth_choice_solve.py', TASK/'src/continuous.py', TASK/'src/direct_actor.py')
STATE = {}


def dump(path, value):
    temporary = path.with_name(f'.{path.name}-{uuid4().hex}')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def chosen(jobs, panel, group, groups):
    pairs = sorted({j['pair_id'] for j in jobs})
    if len(pairs) != 1024 or len(jobs) != 2048:
        raise ValueError('Expected the complete original TRAIN pair design')
    if panel == 4:
        pairs = [pairs[0], pairs[-1]]
    elif panel == 512:
        pairs = pairs[::4]
    elif panel != 2048:
        raise ValueError('Unknown registered panel')
    pick = set(pairs[group::groups])
    return [j for j in jobs if j['pair_id'] in pick]


def source_id():
    lock = json.loads(LOCK.read_bytes())
    if sha(CONTRACT) != lock['contract_sha256'] or sha(TASK/'runtime/smooth-choice-full2048/summary-verified.json') != lock['earlier_complete_sha256']:
        raise ValueError('Changed prespecified experiment or earlier optimum bounds')
    return {f.name:sha(f) for f in SHA_FILES} | {'contract_sha256':lock['contract_sha256']}


def one(job, position):
    actor, corpus, bank = STATE['actor'], STATE['corpus'], STATE['bank']
    observation = observations(corpus, np.array([position]))
    aux = observation[2].numpy()[0].copy()
    source_weight, source_bias = STATE['original']
    base_pose = replay(actor, observation, source_weight, source_bias)
    second_pass, original_logits, inverse, res, singular = readout_inputs(actor, observation)
    if not np.array_equal(base_pose, second_pass):
        raise ValueError('Repeated original readout is inconsistent')
    base_point = embed(base_pose[None])[0]
    names, weights, biases, poses, iterations = [], [], [], [], []

    def save(name, weight, bias, it):
        physical = replay(actor, observation, weight, bias)
        if not np.isfinite(physical).all():
            raise ValueError('A realized finite readout produced a non-finite plan')
        names.append(name)
        weights.append(weight)
        biases.append(bias)
        poses.append(physical)
        iterations.append(it)

    save('base', source_weight, source_bias, 0)
    for k, components in enumerate(BIAS):
        save(f'constant-{k:02d}', np.zeros_like(source_weight), np.asarray(components, dtype=np.float32), 0)
    for protocol, values in job['scores'].items():
        points = job['points']
        hard = select_hard_indices(bank[job['ids']], values)
        for loss in LOSSES:
            trials = loss_candidates(aux, original_logits, points, values, loss, hard)
            for index, (logits, count) in enumerate(trials):
                save(f'{protocol}-{loss}-start{index}', *readout_for(inverse, logits), count)
        candidates = high_candidates(aux, original_logits, base_point, points, values, job['ids'])
        for i, (slot, logits, count) in enumerate(candidates):
            save(f'{protocol}-high{slot:02d}-start{i%2}', *readout_for(inverse, logits), count)
    if len(set(names)) != len(names):
        raise ValueError('An actual readout was assigned the same experiment identity twice')
    return dict(row=job['row'], token=job['token'], session=job['session'], pair_id=job['pair_id'],
                names=np.asarray(names), weights=np.stack(weights), bias=np.stack(biases),
                poses=np.stack(poses), optim_iters=np.asarray(iterations, dtype=np.int32),
                right_inverse_residual=res, singular_values=singular)


def record(pair):
    job, pos = pair
    rows = ROOT/'rows'
    filename = f"row-{job['row']:05d}.npz"
    dest, receipt = rows/filename, rows/filename.replace('.npz','.json')
    with (rows/(filename+'.lock')).open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        if receipt.exists():
            prior = json.loads(receipt.read_bytes())
            if prior['source'] != STATE['source'] or prior['token'] != job['token'] or sha(dest) != prior['sha256']:
                raise ValueError('Existing executable readout belongs to a different experiment')
            return filename, prior['sha256']
        payload = one(job, pos)
        tmp = rows/f'.{filename}-{uuid4().hex}'
        with tmp.open('xb') as stream:
            np.savez_compressed(stream, **payload)
        tmp.replace(dest)
        digest = sha(dest)
        dump(receipt, {'row':job['row'], 'token':job['token'], 'sha256':digest, 'source':STATE['source']})
        return filename, digest


def gate():
    from direct_actor import DirectActor
    for speed in (2.1, 9.8, 33.5):
        aux = np.zeros(24, dtype=np.float32)
        aux[16], aux[8] = speed, -.04
        controls = np.random.default_rng(270421).uniform(-.4, .4, (8, 2))
        point, jac = motion(aux, controls)
        closed = DirectActor.integrate(torch.from_numpy(aux.astype(np.float64))[None],
                                      torch.from_numpy(controls)[None]).numpy()
        if np.max(np.abs(embed(closed)[0] - point)) > 2e-13:
            raise ValueError('Search integration does not match the actual float64 integrator')
        eye = np.eye(16) * 1e-6
        fd = np.stack([(motion(aux, controls.ravel()+e)[0]-motion(aux, controls.ravel()-e)[0])/2e-6 for e in eye], axis=1)
        if np.max(np.abs(fd-jac)) > 3e-7:
            raise ValueError('Search trajectory Jacobian failed the finite-difference check')
    print('Actual float64 integrator and all sixteen derivatives verified at three speeds', flush=True)


def main(panel, group, groups, workers):
    if not (0 <= group < groups <= 32 and 1 <= workers <= 32):
        raise ValueError('Invalid panel split or worker count')
    started = monotonic()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    source = source_id()
    jobs, _ = load_design()
    jobs = chosen(jobs, panel, group, groups)
    corpus, indices, _, _ = load_corpus(jobs)
    with np.load(MENU/'BANK.npz', allow_pickle=False) as bank:
        poses = bank['poses'].copy()
    actors, frozen = load_actors()
    actor = actors[ACTORS.index('primary-s2')].eval()
    layer = actor.control[-1][-1]
    STATE.update(actor=actor, corpus=corpus, bank=poses, source=source,
                 original=(layer.weight.detach().numpy().copy(), layer.bias.detach().numpy().copy()))
    (ROOT/'rows').mkdir(parents=True, exist_ok=True)
    folder = ROOT/f'panel-{panel}'/f'group-{group:02d}'
    folder.mkdir(parents=True, exist_ok=True)
    pairs = list(zip(jobs, indices, strict=True))
    if workers == 1:
        produced = dict(map(record, pairs))
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('fork')) as pool:
            produced = dict(pool.map(record, pairs, chunksize=1))
    dump(folder/'solve.json', {'panel':panel,'group':group,'groups':groups,'rows':produced,
                               'contract_sha256':source['contract_sha256'], 'source':source,
                               'checkpoint_sha256':frozen['models'][ACTORS.index('primary-s2')]['sha256'],
                               'seconds':monotonic()-started})
    print(f'{len(produced)} actual TRAIN scene readouts produced in {monotonic()-started:.1f}s', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gate', action='store_true')
    parser.add_argument('--panel', type=int, choices=(4,512,2048), default=4)
    parser.add_argument('--group', type=int, default=0)
    parser.add_argument('--groups', type=int, default=1)
    parser.add_argument('--workers', type=int, default=1)
    options = parser.parse_args()
    if options.gate:
        gate()
    else:
        main(options.panel, options.group, options.groups, options.workers)
