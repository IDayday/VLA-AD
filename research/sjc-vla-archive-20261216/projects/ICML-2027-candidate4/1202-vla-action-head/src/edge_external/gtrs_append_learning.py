"""Freeze, produce, and measure held-recording source learning curves for the actual-action teacher."""

import argparse
import multiprocessing as mp
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import combinations
import socket
import subprocess
from time import monotonic

import numpy as np

import source_clearance_labels as clearance
from gtrs_append_teacher import OUT as EARLIER, V, actions_at_10hz, head_with_append, order, raw_bindings
from gtrs_teacher_source import TASK, digest, infer, load_teacher, read, utc, verify, write

OUT = TASK / 'runtime/edge-external/gtrs-appended-learning'
DEVKIT_PYTHON = '/mnt/workspace/Alpamayo/1127-batch4-edge-navsim-posttraining/work/ppu-venv/bin/python'
DESIGN = TASK / 'research/edge-external-gtrs-append-learning.md'
FIT_SIZES = (128, 512, 2048)
HELD_SIZE = 384
SEEDS = (271229, 271247, 271293)
TEACHER_TARGETS = ('gtrs-dac', 'w4s-joint', 'native-dac')


def high_action_menu(v, dac, token, include_low):
    near = clearance.choose(v, token)
    ties = [(a,b) for a,b in combinations(near, 2) if np.array_equal(v[a],v[b]) and dac[a]==dac[b]]
    if not ties:
        return []
    preferred = list(ties[0]) + [i for i in near if i not in ties[0]]
    if include_low:
        other = np.flatnonzero(dac < .5)
        if len(other):
            chosen = int(other[v[other].mean(-1).argmax()])
            if chosen not in preferred:
                preferred = preferred[:3] + [chosen]
    return preferred[:4]


def exact_native_dac(tokens, shape):
    receipts = read(clearance.SCALE / 'actions-complete.json')['receipts_sha256']
    row = {token:i for i,token in enumerate(tokens)}
    result = np.full(shape, -1, dtype=np.int8)
    for name, expected in receipts.items():
        folder = clearance.SCALE / name
        verify(folder / 'complete.json', expected)
        proof = read(folder / 'native-v2/complete.json')
        metrics = folder / 'native-v2/metrics.npy'
        names = folder / 'native-v2/tokens.npy'
        for file in (metrics, names):
            verify(file, proof['files_sha256'][file.name])
        selected = np.load(names, allow_pickle=False).astype(str)
        idx = [row[token] for token in selected]
        dac = np.load(metrics, mmap_mode='r', allow_pickle=False)[:, :, proof['metric_names'].index('drivable_area_compliance')]
        if not np.isin(dac, (0.,1.)).all() or (result[idx] >= 0).any():
            raise ValueError('Native DAC refuses fractional scores or duplicate original observations')
        result[idx] = dac.astype(np.int8)
    if (result < 0).any():
        raise ValueError('Incomplete exact native binary labels')
    return result


def freeze():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'roster.json'
    if path.exists():
        raise FileExistsError(path)
    earlier = read(EARLIER / 'engineering.json')
    if earlier['status'] != 'TRUE_CAMERA_APPEND_SEMANTICS_PASSED':
        raise ValueError('The real action append path has not passed its geometry/attention gate')
    metadata = clearance.PACK / 'complete.json'
    signed = read(metadata)
    for name in ('tokens.npy', 'native-student.npy', 'soft-student.npy', 'latent.npy'):
        verify(clearance.PACK / name, signed['files'][name])
    tokens = np.load(clearance.PACK / 'tokens.npy', allow_pickle=False).astype(str)
    native = np.load(clearance.PACK / 'native-student.npy', mmap_mode='r', allow_pickle=False)
    native_v1v2 = native[:, :, :2]
    exact_dac = exact_native_dac(tokens, native_v1v2.shape[:2])
    known = clearance.load_cohort(clearance.BINDING.read_bytes(), 'TRAIN')
    held = {row['recording'] for row in read(clearance.OUT / 'roster.json')['rows'] if row['split']=='held-recordings'}
    groups = defaultdict(list)
    minimum_candidates = 2
    for i in sorted(range(len(tokens)), key=lambda j: order('curve:' + tokens[j])):
        token = tokens[i]
        case = known[token]
        recording = case['log_name'].rsplit('_', 2)[0]
        if len(groups[recording]) >= 160:
            continue
        selected = high_action_menu(native_v1v2[i], exact_dac[i], token, recording not in held)
        if len(selected) >= minimum_candidates:
            groups[recording].append({'token':token, 'row':i, 'case':case, 'recording':recording, 'slots': selected})
    choices = {}
    for label, subset, want in [('fit', set(groups)-held, FIT_SIZES[-1]), ('held', set(groups)&held, HELD_SIZE)]:
        track_order = sorted(subset, key=lambda r: order('curve-recording:' + r))
        rows = [dict(row, split=label) for depth in range(160) for rec in track_order for row in groups[rec][depth:depth+1]]
        if len(rows) < want:
            raise ValueError(f'Insufficient recording-separated original real actions in {label}')
        choices[label] = rows[:want]
    selected = choices['fit'] + choices['held']
    source = raw_bindings(selected, list(range(len(selected))))
    for row in selected:
        raw = source[row['token']]
        if raw['log_name'] != row['case']['log_name']:
            raise ValueError('Original causal camera and native evaluation cache recording mismatch')
        row['raw'] = raw
    write(path, {'rows': selected, 'inputs': {'pack': digest(metadata), 'definition': digest(DESIGN),
                 'actions': digest(clearance.SCALE / 'actions-complete.json'), 'native_binding': digest(clearance.BINDING)},
                 'fit_sizes': FIT_SIZES, 'held_count': HELD_SIZE, 'original_teacher_gate': digest(EARLIER / 'engineering.json'),
                 'sampling': 'Round robin over fixed hashes for independent source recordings; max 4 actual original proposals, exact near-optimal tie first.',
                 'locked_utc': utc()})
    # Reuse the assembled geometry/proposal loader in a private output namespace.
    clearance.OUT = OUT
    clearance.assemble()
    accept_source(selected, exact_dac)


def accept_source(selected=None, exact_dac=None):
    path = OUT / 'roster.json'
    manifest = read(path)
    if selected is None:
        selected = manifest['rows']
    if exact_dac is None:
        packed = clearance.PACK / 'complete.json'
        verify(packed, manifest['inputs']['pack'])
        tokens_file = clearance.PACK / 'tokens.npy'
        verify(tokens_file, read(packed)['files']['tokens.npy'])
        tokens = np.load(tokens_file, allow_pickle=False).astype(str)
        exact_dac = exact_native_dac(tokens, (len(tokens),64))
    cmd = OUT / 'commands.npz'
    verify(cmd, read(OUT/'commands.json')['commands'])
    counts = defaultdict(set)
    with np.load(cmd,allow_pickle=False) as z:
        ids, dacs, tokens = [z[k] for k in ('candidate_id','native_dac','tokens')]
        for i,r in enumerate(selected):
            present = ids[i] >= 0
            if (r['token'] != str(tokens[i]) or ids[i,present].tolist()!=r['slots']
                    or not np.array_equal(dacs[i,present],exact_dac[r['row'],r['slots']])):
                raise ValueError('Assembled native source DAC does not match its raw receipt')
            counts[r['split']].add(r['recording'])
    total_fit = sum(r['split']=='fit' for r in selected)
    if total_fit!=FIT_SIZES[-1] or len(selected)-total_fit!=HELD_SIZE or counts['fit']&counts['held']:
        raise ValueError('Recorded learning curve fit and holdout are incomplete or overlapping')
    write(OUT / 'source-accepted.json', {'status':'PREDECLARED_REAL_NAVTRAIN_ACTIONS_AND_VALUES',
          'roster':digest(path), 'commands':digest(cmd), 'original_teacher_gate':digest(EARLIER / 'engineering.json'),
          'fit':total_fit, 'held':len(selected)-total_fit,
          'reporting':'Only original causally observed TRAIN and independent held source recordings',
          'fit_recordings':len(counts['fit']), 'held_recordings':len(counts['held']),
          'fit_dac_negative_candidates':int(sum(np.count_nonzero(exact_dac[r['row'],r['slots']] < .5)
                                                for r in selected if r['split']=='fit')),
          'created_utc':utc()})


def source():
    cert = read(OUT / 'source-accepted.json')
    roster, commands = OUT/'roster.json', OUT/'commands.npz'
    verify(roster, cert['roster'])
    verify(commands, cert['commands'])
    return cert, read(roster)['rows']


def initializer():
    clearance.OUT = OUT
    clearance.init_engine()


def clearance_labels(workers):
    cert, rows = source()
    earlier_rows = read(clearance.OUT / 'roster.json')['rows']
    labels = read(clearance.OUT / 'labels.json')
    if labels['source'] != digest(clearance.OUT / 'roster.json') or labels['commands'] != digest(clearance.OUT / 'commands.npz'):
        raise ValueError('Prior ROAD archive changed')
    old = {case['token']:(r,x) for case,r,x in zip(earlier_rows, labels['rows'], range(len(earlier_rows)),strict=True)}
    final = {}
    pending = []
    with np.load(OUT/'commands.npz', allow_pickle=False) as new, np.load(clearance.OUT/'commands.npz', allow_pickle=False) as old_commands:
        actions, ids, dac = [new[name] for name in ('poses','candidate_id','native_dac')]
        previous_ids,previous_poses = [old_commands[name] for name in ('candidate_id','poses')]
        for i, row in enumerate(rows):
            if row['split'] != 'held':
                continue
            j = ids[i] >= 0
            if row['token'] in old:
                truth, old_row = old[row['token']]
                candidates = dict(zip(previous_ids[old_row,previous_ids[old_row]>=0],range(len(truth['future_clearance_m'])),strict=True))
                if all(int(cid) in candidates for cid in ids[i,j]):
                    ordered = [candidates[int(cid)] for cid in ids[i,j]]
                    np.testing.assert_array_equal(previous_poses[old_row, ordered], actions[i,j])
                    final[row['token']] = {'token':row['token'], 'future_clearance_m':np.asarray(truth['future_clearance_m'])[ordered].tolist(),
                                           'reused_geometry':True, 'exact_native_corner_matches':all(a==b for a,b in zip(truth['raw_native_corner_dac'],truth['union_corner_dac'],strict=True))}
                    continue
            pending.append((row, actions[i,j], dac[i,j]))
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn'), initializer=initializer) as pool:
        for item in pool.map(clearance.geometry, pending, chunksize=3):
            final[item['token']] = {'token':item['token'], 'future_clearance_m':item['future_clearance_m'],
                                    'reused_geometry':False,
                                    'exact_native_corner_matches':item['raw_native_corner_dac']==item['union_corner_dac'],
                                    'native_sim_execution_sha256':item['native_sim_execution_sha256']}
    bad = sorted(token for token,value in final.items() if not value['exact_native_corner_matches'])
    if bad or len(final) != HELD_SIZE:
        raise ValueError(f'Incorrect native union geometry or insufficient held coverage: {bad}')
    write(OUT / 'held-clearance.json', {'status':'EXACT_ORIGINAL_NATIVE_10HZ_BOUNDARIES', 'roster':cert['roster'],
          'commands':cert['commands'], 'reused_shortcut_cases':len(final)-len(pending), 'results':final})


def appended_dac(model, vocab, camera, actions):
    import torch

    head = model._trajectory_head
    shared = {}
    hook = head.register_forward_hook(lambda _, args, output: shared.update(args=args, before=output))
    try:
        _, native = infer(camera, model, vocab, 'cuda')
    finally:
        hook.remove()
    with torch.inference_mode():
        additional = actions_at_10hz(actions)
        before = shared.pop('before')
        raw, _ = head_with_append(head, shared['args'], additional, 'cuda')
        before_p = before['drivable_area_compliance'][0].sigmoid()
        after_p = raw['drivable_area_compliance'][0].sigmoid()
        original_score = raw['scores'][0,:V]
        original_retained = int(original_score.argmax().item())==native
        dac_logits = raw['drivable_area_compliance'][0,V:].cpu().numpy()
        dac_soft = after_p[V:].cpu().numpy()
        p95_drift = float(torch.quantile((before_p-after_p[:V]).abs(),.95).item())
    if not np.isfinite(dac_logits).all() or len(dac_logits)!=len(actions):
        raise ValueError('Missing finite actual student action logits')
    return {'token':camera['token'], 'dac_logits':dac_logits.tolist(),'dac_probabilities':dac_soft.tolist(),
            'original_top1_retained':original_retained,'original_dac_p95_delta':p95_drift}


def expected_indices(rows, rank, width):
    queue = sorted(range(len(rows)),key=lambda i:(rows[i]['raw']['raw_path'],rows[i]['raw']['frame_index']))
    return queue[rank::width]


def score_rank(rank, width, smoke=False):
    import torch

    torch.set_num_threads(1)
    cert, rows = source()
    target = OUT / ('dsw-gate.json' if smoke else f'rank-{rank:02}.json')
    intended = [0,127,2047,2048,2176,2431] if smoke else expected_indices(rows, rank, width)
    if target.is_file():
        old = read(target)
        if old['roster'] != cert['roster'] or list(map(int,old['rows'])) != sorted(intended):
            raise ValueError('A prior teacher receipt is bound to another data assignment')
        return
    begin = monotonic()
    model, vocab, identity = load_teacher('cuda')
    results = {}
    with np.load(OUT / 'commands.npz', allow_pickle=False) as packed:
        poses, slot = [packed[k] for k in ('poses','candidate_id')]
        for i in intended:
            results[str(i)] = appended_dac(model, vocab, rows[i]['raw'], poses[i,slot[i]>=0])
            if len(results)%16==0:
                print(rank,len(results),len(intended),round(monotonic()-begin,1),flush=True)
    write(target, {'status':'ACTUAL_10HZ_APPEND_DAC', 'created_utc':utc(),'roster':cert['roster'],
          'commands':cert['commands'],'rows':results,'checkpoint':identity,'elapsed_s':monotonic()-begin,
          'uuid':str(torch.cuda.get_device_properties(0).uuid)})


def produce():
    import torch

    cert, rows = source()
    if torch.cuda.device_count()!=16 or os.environ.get('COMPUTE_POOL_NODE')!=socket.gethostname():
        raise ValueError('Formal teacher supervision must follow the bound 16-PPU queue')
    stage = read(OUT/'dsw-gate.json')
    if stage['roster']!=cert['roster'] or stage['commands']!=cert['commands'] or len(stage['rows'])!=6:
        raise ValueError('Wrong six-real-scene source bridge')
    devices = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    with ThreadPoolExecutor(16) as pool:
        def launch(item):
            rank, device = item
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
                     OPENBLAS_NUM_THREADS='1',PYTHONFAULTHANDLER='1',PYTHONDONTWRITEBYTECODE='1')
            subprocess.run([DEVKIT_PYTHON, '-Bu', __file__, 'rank', '--rank', str(rank)], env=env, check=True)
        list(pool.map(launch, enumerate(devices)))
    scored = {}
    noted = set()
    parts = {}
    for rank in range(16):
        location = OUT / f'rank-{rank:02}.json'
        result = read(location)
        idxs = expected_indices(rows,rank,16)
        if (result['roster']!=cert['roster'] or result['commands']!=cert['commands']
                or set(map(int,result['rows']))!=set(idxs) or result['uuid'] in noted):
            raise ValueError('Teacher source scene/physical sharding mismatch')
        noted.add(result['uuid'])
        parts[str(rank)]=digest(location)
        for i in idxs:
            label = result['rows'][str(i)]
            if rows[i]['token']!=label['token'] or str(i) in scored:
                raise ValueError('Missing/duplicated real causal source frame')
            scored[str(i)] = label
    if len(scored)!=len(rows):
        raise ValueError('Incomplete source teacher coverage')
    for i,v in stage['rows'].items():
        if np.max(abs(np.asarray(v['dac_logits'])-np.asarray(scored[i]['dac_logits'])))>2e-5:
            raise ValueError(f'Physical DSW/DLC GTRS value mismatch at original training row {i}')
    write(OUT/'labels-accepted.json', {'status':'COMPLETE_MATCHED_REAL_PPU_SOURCE_TEACHER', 'roster':cert['roster'],
          'commands':cert['commands'],'parts':parts,'devices':sorted(noted),'rows':scored,'real_cases':len(rows)})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('freeze','verify-source','geometry','smoke','rank','labels'))
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--rank',type=int,default=0)
    flags=parser.parse_args()
    if flags.stage=='rank':
        score_rank(flags.rank,16)
    elif flags.stage=='smoke':
        score_rank(0,1,True)
    elif flags.stage=='geometry':
        clearance_labels(flags.workers)
    elif flags.stage=='freeze':
        freeze()
    elif flags.stage=='verify-source':
        accept_source()
    else:
        produce()
