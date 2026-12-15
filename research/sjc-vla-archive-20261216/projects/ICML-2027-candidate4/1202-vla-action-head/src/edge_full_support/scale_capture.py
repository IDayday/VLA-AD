"""Publish immutable full-A G2 action/latent partitions using the registered FP32 forward."""

import argparse
import os
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import torch

SRC = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SRC / name) for name in ('edge_proposals', 'edge_world')]
from full_support_capture import (BONE, FILES, PANEL, ROOT as PRIORITY_SUPPORT, TASK, forward, frozen_head,
                                  observations, roster, verify_capture)
from full_fit import SOURCE, bound_train, verified_npy
from export import ROOT as WORLD, read, teacher, write_json


ROOT = TASK / 'runtime/edge-scale-support'
PLAN = ROOT / 'plan'
CONTRACT = TASK / 'research/edge-scaled-support.md'
PRIOR = PRIORITY_SUPPORT / 'fit' / BONE / 'winner-271011'
SEED = 271011
COUNT = 72075
NODES = ('dlch36bkb1sl1c3u-master-0', 'dlc1y655hnd6ohva-master-0')
PARTS = 16
SHAPES = ((64, 8, 3), (64, 224), (64, 2))
sha = teacher.sha


def admitted():
    host = socket.gethostname()
    if (host not in NODES or os.environ.get('COMPUTE_POOL_NODE') != host
            or not os.environ.get('COMPUTE_POOL_TASK')):
        raise RuntimeError('Full-A scalars and actions run only on the admitted DLC nodes')
    return host


def key(part):
    return f'part-{part:02d}'


def make_plan():
    mapped, _, _, feature_sha = bound_train(BONE, 'fit')
    wanted = dict(zip(mapped.tokens.tolist(), range(len(mapped.tokens)), strict=True))
    original = ('priority-fit', 'full-fit-part-1', 'full-fit-part-2', 'full-fit-part-3')
    rows, upstream = {}, {}
    for tag in original:
        registered = WORLD / tag / 'plan.json'
        raw = registered.with_name('rows.json')
        plan = read(registered)
        if sha(raw) != plan['rows_sha256']:
            raise ValueError(f'Changed approved causal inputs for {tag}')
        members = read(raw)
        if len(members) != plan['count']:
            raise ValueError(f'Wrong causal source count for {tag}')
        upstream[tag] = plan['rows_sha256']
        for row in members:
            token = row['token']
            if token in rows or token not in wanted or row['index'] != mapped.indices[wanted[token]]:
                raise ValueError('The World4Scorer causal locator and frozen G2 FIT identities differ')
            rows[token] = row
    small = set(roster('fit'))
    if rows.keys() != wanted.keys() or len(rows) != COUNT or not small.issubset(rows):
        raise ValueError('The full-A manifest must cover all 72,075 accepted FIT cases')
    ordered = sorted(rows.values(), key=lambda r: (r['raw_path'], r['frame_index'], r['token']))
    sizes = np.array_split(np.arange(COUNT), PARTS)
    entries = {}
    for part, ii in enumerate(sizes):
        manifest = PLAN / f'{key(part)}.json'
        manifest.parent.mkdir(exist_ok=True, parents=True)
        included = [ordered[i] for i in ii]
        positions = [{'position': wanted[r['token']], **r} for r in included]
        write_json(manifest, positions)
        entries[key(part)] = dict(count=len(positions), sha256=sha(manifest),
            priority_count=sum(r['token'] in small for r in positions))
    result = dict(status='FULL_A_CAUSAL_PARTITIONS_FIXED', count=COUNT, parts=entries,
                  scope='source-FIT-A-only', ordering='raw_path/frame_index/token', bone=BONE, seed=SEED,
                  source_sha256=sha(SOURCE / 'complete.json'), causal_tables=upstream,
                  feature_acceptance_sha256=feature_sha, contract_sha256=sha(CONTRACT))
    write_json(PLAN / 'complete.json', result)
    print({name: row['count'] for name, row in entries.items()}, flush=True)


def bound_plan():
    manifest = read(PLAN / 'complete.json')
    if (manifest['status'] != 'FULL_A_CAUSAL_PARTITIONS_FIXED' or manifest['count'] != COUNT
            or set(manifest['parts']) != {key(i) for i in range(PARTS)}
            or manifest['contract_sha256'] != sha(CONTRACT)
            or manifest['source_sha256'] != sha(SOURCE / 'complete.json')):
        raise ValueError('The registered full-A scale contract or immutable source changed')
    return manifest


def part_rows(manifest, part):
    path = PLAN / f'{key(part)}.json'
    chunk = manifest['parts'][key(part)]
    rows = read(path)
    if len(rows) != chunk['count'] or sha(path) != chunk['sha256'] or len({row['token'] for row in rows}) != len(rows):
        raise ValueError(f'The fixed partition changed in {path}')
    return rows, chunk


def get_priority(proof):
    if (proof['reference_receipt_sha256'] != sha(PRIOR / 'complete.json')
            or proof['plan_sha256'] != sha(PLAN / 'complete.json')):
        raise ValueError('Prior full-A priority panel identity changed')
    with np.load(PRIOR / 'actions.npz', allow_pickle=False) as z:
        tokens, actions = z['tokens'], z['poses']
    if len(tokens) != 5120 or not np.array_equal(tokens, roster('fit')):
        raise ValueError('Expected the exact 5,120-row capture from the same full-A weight')
    latent = np.load(PRIOR / 'latent.npy', mmap_mode='r', allow_pickle=False)
    logits = np.load(PRIOR / 'original-logits.npy', mmap_mode='r', allow_pickle=False)
    return (actions, latent, logits), {token: i for i, token in enumerate(tokens)}


def bind_priority():
    node = admitted()
    plan = bound_plan()
    frozen, model_id = frozen_head(SEED)
    original_sha = verify_capture(PRIOR, dict(role='fit', bone=BONE, seed=SEED, rows=5120,
                                             device='cpu', threads=1, smoke=False, **model_id))
    proof = dict(status='FULL_A_PRIORITY_EXACT', reference_receipt_sha256=original_sha,
                 plan_sha256=sha(PLAN / 'complete.json'), node=node, **model_id)
    reference, _ = get_priority(proof)
    mapped, _, evidence, feature_sha = bound_train(BONE, 'fit')
    if feature_sha != plan['feature_acceptance_sha256']:
        raise ValueError('The verified full Edge feature collection changed')
    aux = verified_npy(SOURCE, evidence, 'fit-aux.npy')
    index = {token: i for i, token in enumerate(mapped.tokens.tolist())}
    tokens = roster('fit')
    batch_starts = (0, 1696, 3392, 5088)
    for start in batch_starts:
        batch_tokens = tokens[start:start+32]
        ii = np.asarray([index[token] for token in batch_tokens])
        batch = observations(BONE, 'fit', batch_tokens, 'cpu')
        gathered = mapped.gather(ii)
        gathered['aux'] = torch.from_numpy(aux[ii].copy())
        integral = {'z': torch.uint16, 'query': torch.uint16, 'aux': torch.int32}
        if any(not torch.equal(gathered[k].view(dtype), batch[k].view(dtype)) for k, dtype in integral.items()):
            raise ValueError('Dense priority and the packed A features differ')
        current = forward(frozen, gathered, len(ii))
        for value, expected in zip(current, reference, strict=True):
            np.testing.assert_array_equal(value.view(np.uint32), expected[start:start+32].view(np.uint32))
    write_json(ROOT / 'priority-binding.json', {**proof, 'verified_real_scenes': 128,
               'inputs_outputs_bitwise': True, 'reused_scenes': 5120, 'batch_starts': batch_starts})
    print('Accepted exact full-A priority binding on 128 real scenes', flush=True)


def part_capture(part):
    location = admitted()
    plan = bound_plan()
    manifest_sha = sha(PLAN / 'complete.json')
    rows, entry = part_rows(plan, part)
    start = monotonic()
    model, checkpoint = frozen_head(SEED)
    bound = read(ROOT / 'priority-binding.json')
    if (bound['status'] != 'FULL_A_PRIORITY_EXACT' or not bound['inputs_outputs_bitwise']
            or bound['weights_sha256'] != checkpoint['weights_sha256']):
        raise ValueError('Expected exact frozen full-A same-weight priority proof')
    target = ROOT / key(part)
    tokens = np.array([r['token'] for r in rows])
    source_indices = np.array([r['position'] for r in rows], dtype=np.int64)
    identity = dict(status='FULL_A_G2_FP32_PART_ACCEPTED', bone=BONE, seed=SEED, part=part,
                    rows=len(rows), plan_sha256=manifest_sha, partition_sha256=entry['sha256'],
                    priority_binding_sha256=sha(ROOT / 'priority-binding.json'),
                    reused_count=entry['priority_count'], contract_sha256=plan['contract_sha256'], **checkpoint)
    if (target / 'complete.json').is_file():
        verify_capture(target, identity)
        return
    mapped, _, evidence, feature_sha = bound_train(BONE, 'fit')
    if (feature_sha != plan['feature_acceptance_sha256']
            or not np.array_equal(mapped.tokens[source_indices], tokens)
            or not np.array_equal(mapped.indices[source_indices], [r['index'] for r in rows])):
        raise ValueError('The causal Edge FIT source does not match the fixed part')
    aux = verified_npy(SOURCE, evidence, 'fit-aux.npy')
    panel, panel_index = get_priority(bound)
    old = np.asarray([panel_index.get(token, -1) for token in tokens])
    reuse, fresh = np.flatnonzero(old >= 0), np.flatnonzero(old < 0)
    if len(reuse) != entry['priority_count']:
        raise ValueError('The full-A part forgets shared priority identities')
    with TemporaryDirectory(dir=ROOT,prefix=f'.{key(part)}-') as scratch:
        stage = Path(scratch) / 'frozen'
        stage.mkdir()
        action = np.empty((len(rows), *SHAPES[0]), np.float32)
        latent, logits = [np.lib.format.open_memmap(stage / name, mode='w+', dtype=np.float32,
                                               shape=(len(rows), *shape))
                         for name, shape in zip(tuple(FILES)[1:], SHAPES[1:], strict=True)]
        output = action, latent, logits
        for result, saved in zip(output, panel, strict=True):
            result[reuse] = saved[old[reuse]]
        for start_row in range(0, len(fresh), 32):
            ids = fresh[start_row:start_row+32]
            source = source_indices[ids]
            features = mapped.gather(source)
            features['aux'] = torch.from_numpy(aux[source].copy())
            for result, new in zip(output, forward(model, features, len(ids)), strict=True):
                result[ids] = new
        for result, saved in zip(output, panel, strict=True):
            np.testing.assert_array_equal(result[reuse].view(np.uint32), saved[old[reuse]].view(np.uint32))
        latent.flush()
        logits.flush()
        np.savez(stage / 'actions.npz', tokens=tokens, poses=action)
        write_json(stage / 'complete.json', {**identity, 'node': location, 'elapsed_s': monotonic()-start,
            'same_full_a_priority_bitwise': True, **{field: sha(stage / name) for name, field in FILES.items()}})
        stage.rename(target)
    print(key(part), len(rows), len(reuse), monotonic()-start, flush=True)


def verify_all():
    admitted()
    plan = bound_plan()
    gate = read(ROOT / 'priority-binding.json')
    panel, index = get_priority(gate)
    seen, reused, receipts = set(), 0, {}
    for part in range(PARTS):
        directory = ROOT / key(part)
        rows, entry = part_rows(plan, part)
        proof = read(directory / 'complete.json')
        tokens = [r['token'] for r in rows]
        if seen.intersection(tokens):
            raise ValueError('Duplicate scenarios in the committed action surface')
        seen.update(tokens)
        expected = dict(rows=len(rows), part=part, seed=SEED, partition_sha256=entry['sha256'],
                        weights_sha256=gate['weights_sha256'], plan_sha256=gate['plan_sha256'],
                        reused_count=entry['priority_count'], same_full_a_priority_bitwise=True)
        receipts[key(part)] = verify_capture(directory, expected)
        i = np.array([j for j,t in enumerate(tokens) if t in index], dtype=np.int64)
        old = np.array([index[tokens[j]] for j in i], dtype=np.int64)
        reused += len(i)
        with np.load(directory / 'actions.npz', allow_pickle=False) as data:
            np.testing.assert_array_equal(data['tokens'], tokens)
            arrays = (data['poses'], *(np.load(directory / name, mmap_mode='r') for name in tuple(FILES)[1:]))
            for array, expected, shape in zip(arrays, panel, SHAPES, strict=True):
                if array.shape != (len(tokens), *shape) or array.dtype != np.dtype('float32'):
                    raise ValueError('Stored action/latent axes or FP32 dtype differ')
                np.testing.assert_array_equal(array[i].view(np.uint32), expected[old].view(np.uint32))
    if len(seen) != COUNT or reused != 5120:
        raise ValueError('Wrong full-A action set or shared priority coverage')
    write_json(ROOT / 'actions-complete.json', dict(status='FULL_A_SCALED_ACTIONS_ACCEPTED', count=COUNT,
        reused_count=reused, same_full_a_priority_bitwise=True, receipts_sha256=receipts,
        plan_sha256=gate['plan_sha256'], weights_sha256=gate['weights_sha256']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('plan', 'bind', 'capture', 'verify'))
    parser.add_argument('--part', type=int, choices=range(PARTS))
    opt = parser.parse_args()
    torch.set_num_threads(1)
    if opt.phase == 'plan':
        make_plan()
    elif opt.phase == 'bind':
        bind_priority()
    elif opt.phase == 'capture':
        if opt.part is None:
            parser.error('capture requires --part')
        part_capture(opt.part)
    else:
        verify_all()
