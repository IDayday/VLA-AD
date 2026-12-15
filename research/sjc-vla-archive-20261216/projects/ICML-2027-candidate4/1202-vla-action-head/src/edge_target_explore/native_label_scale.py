"""Matched 5,120 / 72,075 native teacher / student label factorial."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from anchor_explore import ROOT as ANCHOR, TASK, digest, read, unchanged, validated_score
from bc_expand import SOURCE, array, atomic_file, bind, verified_npy
from recording_selection import per_scene

sys.path.insert(0, str(TASK / 'src/edge_full_support'))
from calibrate import checkpoint, model_from_weights


PLAN = TASK / 'research/edge-native-label-scale-factorial.md'
RUN = TASK / 'runtime/edge-target-explore/native-label-scale'
PACK = TASK / 'runtime/edge-scale-support/packed'
TEACHER = TASK / 'runtime/edge-world-teacher/full-native'
PILOT = TASK / 'runtime/edge-own-support/fit/release/winner-271011'
ACTOR = checkpoint(271011, 'original')
SIGNED_MODEL = ACTOR.with_name('complete.json')
SIZE = (5120, 72075)
LABEL = ('teacher', 'student')
MODELS = tuple(f'{label}-{n}' for n in SIZE for label in LABEL)
SEED = 271597
STEPS = 2254
BATCH = 64
LR = .00032
DECAY = .015


def teacher_columns(expected):
    source, cond = [], {}
    for key in ('v1', 'v2'):
        file = TEACHER / f'{key}-returns.npz'
        proof = TEACHER / f'{key}-complete.json'
        meta = read(proof)
        if (meta['scenes'] != len(expected) or meta['native_actions'] != len(expected) * 64
                or meta['protocol'] != key or meta['sha256'] != digest(file)
                or meta['status'] != 'COMPLETE_FULL_NATIVE_SCORE_SUPERVISION'):
            raise ValueError('Missing full teacher-position native score archive')
        for folder, hash_value in meta['source_receipts'].items():
            native = TASK / folder / 'complete.json'
            if digest(native) != hash_value:
                raise ValueError(f'Changed teacher-position native source receipt: {folder}')
        with np.load(file, allow_pickle=False) as archive:
            lookup = archive['tokens'].astype(str)
            positions = np.searchsorted(lookup, expected)
            if len(set(lookup)) != len(expected) or not np.array_equal(lookup[positions], expected):
                raise ValueError('The full teacher native score slots do not align with the original A population')
            source.append(archive['values'][positions].astype(np.float32))
        cond[key] = {'returns': bind(file), 'proof': bind(proof)}
    return np.stack(source, -1), cond


def prepare():
    data = read(PACK / 'complete.json')
    source = read(SOURCE / 'complete.json')
    fit = verified_npy(SOURCE, source, 'fit-rows.npy')
    tokens = array('TRAIN', 'token')[fit].astype(str)
    sessions = array('TRAIN', 'session')[fit].astype(str)
    base = read(SIGNED_MODEL)
    if (len(fit), len(set(tokens)), len(set(sessions)), base['identity']['seed']) != (72075,72075,85,271011):
        raise ValueError('Require the original fixed G2 winner and complete source A')
    keys = PACK / 'tokens.npy'
    latent, student_labels = (PACK / name for name in ('latent.npy', 'native-student.npy'))
    if (base['weights_sha256'] != digest(ACTOR) or any(data['files'][p.name] != digest(p) for p in (keys, latent, student_labels))
            or not np.array_equal(np.load(keys, allow_pickle=False).astype(str), tokens)):
        raise ValueError('The full-A original student inference and training rows have changed')
    source_parts = TASK / 'runtime/edge-scale-support/actions-complete.json'
    for slug, identity in read(source_parts)['receipts_sha256'].items():
        part = source_parts.parent / slug
        receipt = part / 'complete.json'
        if digest(receipt) != identity or read(receipt)['weights_sha256'] != base['weights_sha256']:
            raise ValueError('A frozen student action capture differs from the current original winner')
        packed_index = data['source_shards'][str(int(slug.rsplit('-',1)[-1]))]
        if packed_index['capture'] != identity or any(digest(part / ('native-' + v) / 'complete.json') != h
                                                      for v, h in packed_index['native'].items()):
            raise ValueError('The student scores did not come from the same captured physical actions')
    teacher, teacher_proofs = teacher_columns(tokens)
    saved = np.load(student_labels, mmap_mode='r', allow_pickle=False)
    if teacher.shape != saved.shape or saved.shape != (72075,64,2) or any(
        not np.isfinite(y).all() or y.min() < 0. or y.max() > 1. for y in (teacher, saved)
    ):
        raise ValueError('The full native labels must provide two valid official values per fixed slot')
    pilot = PILOT / 'training-labels.npz'
    if read(PILOT / 'labels.json')['sha256'] != digest(pilot):
        raise ValueError('Changed original 5,120-scene roster')
    locations = {key: i for i, key in enumerate(tokens)}
    with np.load(pilot, allow_pickle=False) as file:
        small = np.asarray([locations[key] for key in file['tokens'].astype(str)], dtype=np.int64)
        small_teacher = file['native-teacher']
        pilot_student = file['native-student']
    if len(set(small)) != 5120 or not np.array_equal(teacher[small], small_teacher):
        raise ValueError('5,120 nested source membership or teacher labels do not match the verified full cache')
    emitted = {}
    for key, values in (('teacher.npy', teacher), ('nested.npy', small)):
        file = RUN / key
        if not file.is_file():
            file.parent.mkdir(exist_ok=True, parents=True)
            atomic_file(file, lambda stream: np.save(stream, values, allow_pickle=False))
        elif not np.array_equal(np.load(file, allow_pickle=False), values):
            raise ValueError('Previously derived exact row order differs')
        emitted[key] = bind(file)
    proof = {'plan': bind(PLAN), 'generator': bind(ACTOR), 'full_rows': len(tokens), 'full_recordings': len(set(sessions)),
             'nested_rows': len(small), 'nested_recordings': len(set(sessions[small])),
             'source_token_order': bind(keys), 'nested_original_receipt': bind(PILOT/'labels.json'),
             'dense_source': bind(PACK/'complete.json'), 'student_capture': bind(source_parts),
             'teacher': teacher_proofs, 'student_labels': bind(student_labels), 'latents': bind(latent), 'derived': emitted,
             'legacy_student_labels_mae_against_same_token_full': float(np.mean(np.abs(saved[small]-pilot_student))),
             'teacher_nested_bitwise': True, 'batch': BATCH, 'steps': STEPS, 'predeclared_seed': SEED}
    unchanged(RUN / 'source-frozen.json', proof)
    print({k: v for k, v in proof.items() if 'rows' in k or 'recordings' in k or 'legacy' in k}, flush=True)


def schedule(size, seed, small):
    rng = np.random.default_rng(np.random.SeedSequence([seed, size]))
    enough = STEPS * BATCH
    pool = small if size == SIZE[0] else np.arange(SIZE[1])
    parts = []
    for _ in range((enough + size - 1) // size):
        parts.append(rng.permutation(pool))
    return np.concatenate(parts)[:enough].reshape(STEPS,BATCH)


def train(label, n, seed, smoke=False):
    if not smoke and not socket.gethostname().startswith(('dlc1y655hnd6ohva-', 'dlch36bkb1sl1c3u-')):
        raise ValueError('Formal training requires spare CPU in one of the two authorized DLC jobs')
    torch.set_num_threads(4)
    meta = read(RUN/'source-frozen.json')
    data = np.load(PACK/'latent.npy', mmap_mode='r', allow_pickle=False)
    index = np.load(RUN/'nested.npy', allow_pickle=False)
    target = np.load(TASK / (meta['student_labels'] if label == 'student' else meta['derived']['teacher.npy'])['path'],
                     mmap_mode='r', allow_pickle=False)
    example = schedule(n,seed,index)
    limit = 1 if smoke else STEPS
    actual = example[:limit] if not smoke else example[:1,:4]
    model = model_from_weights(ACTOR, meta['generator']['sha256'])
    head = model.value.train().requires_grad_(True)
    opt = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=DECAY)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=.000032)
    location = RUN / ('engineering' if smoke else 'trained') / str(seed) / f'{label}-{n}'
    time = monotonic()
    results = []
    for rows in actual:
        z, y = [torch.from_numpy(m[rows]) for m in (data,target)]
        loss = F.binary_cross_entropy_with_logits(head(z), y)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        cosine.step()
        results.append(float(loss.detach()))
    if not np.isfinite(results).all():
        raise ValueError('Nonfinite pure native score-head loss')
    location.mkdir(exist_ok=True, parents=True)
    weights = location / 'value.pt'
    if not weights.is_file():
        atomic_file(weights, lambda handle: torch.save(head.state_dict(),handle))
    else:
        prior = torch.load(weights, map_location='cpu', weights_only=True)
        if any(not torch.equal(x, prior[k]) for k,x in head.state_dict().items()):
            raise ValueError('Retry did not reproduce the original fixed seed weights')
    summary = {'label': label, 'unique_scenes': n, 'seed': seed, 'smoke': smoke, 'updates': len(actual), 'exposures': actual.size,
               'source': bind(RUN/'source-frozen.json'), 'weights': bind(weights), 'loss_mean': float(np.mean(results)),
               'order_sha256': hashlib.sha256(actual.astype('<i8', copy=False).tobytes()).hexdigest()}
    unchanged(location/'complete.json', summary)
    print(summary, 'seconds', monotonic()-time, flush=True)


def launch(seed):
    with ThreadPoolExecutor(4) as workers:
        def lane(pair):
            label,n=pair
            subprocess.run([sys.executable,'-Bu',str(Path(__file__)), 'train','--label',label,'--size',str(n),'--seed',str(seed)],
                           check=True,cwd=TASK,env={**os.environ,'OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'4'})
        list(workers.map(lane, ((label,n) for n in SIZE for label in LABEL)))
    done = RUN/'trained'/str(seed)
    metadata = {name: read(done/name/'complete.json') for name in MODELS}
    for n in SIZE:
        one,two = [metadata[f'{label}-{n}'] for label in LABEL]
        if one['order_sha256'] != two['order_sha256'] or any(x['updates'] != STEPS or x['exposures'] != STEPS*BATCH for x in (one,two)):
            raise ValueError('The matched training steps and presentations changed')
    unchanged(done/'complete.json', {name: bind(done/name/'complete.json') for name in MODELS})


def export(seed):
    from physical_eval import assets

    torch.set_num_threads(2)
    init = read(RUN/'source-frozen.json')['generator']
    menu = TASK/'runtime/edge-credible-ties/cohorts/TEST/complete.json'
    menu_proof = read(menu)
    six = TASK/'delivery/edge-g2-94-92/weights/six-components.pt'
    if menu_proof['reference'] != digest(six):
        raise ValueError('Official observations must contain the exact same underlying menu')
    previous = torch.load(ACTOR, map_location='cpu', weights_only=True)
    same_generator = torch.load(six, map_location='cpu', weights_only=True)
    if set(previous) != set(same_generator) or any(
        not torch.equal(previous[name], same_generator[name]) for name in previous if not name.startswith('value.')
    ):
        raise ValueError('The cached official candidates use a different original generator configuration')
    tokens, paths, latent, _, _ = assets('TEST')
    if len(set(tokens)) != 12146 or paths.shape != (12146,65,8,3) or latent.shape != (12146,64,224):
        raise ValueError('The four models must use the same complete actual G2 proposals and score conditions')
    release = RUN/'trained'/str(seed)/'complete.json'
    lanes = read(release)
    records = {}
    chosen_slots = {'tokens': tokens}
    original_model = model_from_weights(ACTOR, init['sha256']).value
    original_history = TASK/'runtime/edge-scale-support/evaluation/base/TEST/original-l0.json'
    baseline = read(original_history)
    with torch.inference_mode():
        original_indices = np.concatenate([
            original_model(torch.from_numpy(np.array(latent[i:i+96], copy=True))).sigmoid().mean(-1).argmax(1).numpy()
            for i in range(0, len(tokens), 96)
        ])
    cached_original = paths[np.arange(len(tokens)), original_indices]
    full_predicted = np.asarray([baseline[token] for token in tokens], dtype=np.float32)
    max_original_difference = float(np.max(np.abs(cached_original-full_predicted)))
    if max_original_difference > 1e-5:
        raise ValueError('The cached original scorer did not reproduce the independent native original forecast')
    for name in MODELS:
        signed = TASK/lanes[name]['path']
        if bind(signed) != lanes[name]:
            raise ValueError('The official scorer was not signed by the paired continuation')
        row = read(signed)
        weights = TASK/row['weights']['path']
        if digest(weights) != row['weights']['sha256']:
            raise ValueError('Changed exact native score-head weights')
        model = model_from_weights(ACTOR, init['sha256']).value
        model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True), strict=True)
        with torch.inference_mode():
            ids = np.concatenate([model(torch.from_numpy(np.array(latent[i:i+96], copy=True))).sigmoid().mean(-1).argmax(1).numpy()
                                  for i in range(0,len(tokens),96)])
        chosen = paths[np.arange(len(tokens)), ids]
        prediction = RUN/'official'/str(seed)/(name+'.json')
        if not np.isfinite(chosen).all() or chosen.shape != (12146,8,3):
            raise ValueError('The winner did not emit a complete vector of real action commands')
        unchanged(prediction, dict(zip(tokens.tolist(),chosen.tolist(),strict=True)))
        records[name] = {'predictions':bind(prediction),'weights':bind(weights)}
        chosen_slots[name] = ids
    unchanged(RUN/'official'/str(seed)/'exports.json', {'models': records, 'source': bind(release), 'scenes': len(tokens),
              'official_menu': bind(menu), 'independent_original': bind(original_history), 'max_original_difference': max_original_difference,
              'student_minus_teacher_changed_slots': {str(n): int((chosen_slots[f'student-{n}'] != chosen_slots[f'teacher-{n}']).sum()) for n in SIZE}})


def native(seed, protocol):
    home = RUN/'official'/str(seed)
    ex = read(home/'exports.json')
    files = {name: home/(name+'.json') for name in MODELS}
    if any(bind(path) != ex['models'][name]['predictions'] for name,path in files.items()):
        raise ValueError('An actual forecast from the fixed critic experiment changed')
    destination = home/protocol
    if not destination.is_dir():
        with TemporaryDirectory(dir=home) as temp:
            staged = Path(temp)/protocol
            cmd=[sys.executable,'-Bu','src/score_policies.py','--protocol',protocol,'--split','TEST','--workers','12',
                 '--verify-scenes','16','--output',str(staged)]
            for name,path in files.items():
                cmd.extend(('--predictions',f'{name}={path}'))
            subprocess.run(cmd,check=True,cwd=TASK,env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
            staged.rename(destination)
    complete = destination/'complete.json'
    accepted = read(complete)
    v2 = ANCHOR/'NAVTEST/v2'
    reference = per_scene(v2,read(v2/'complete.json'),'bc-mean-joint-a33')
    indices = reference.log_name.str.rsplit('_',n=2).str[0]
    recordings, membership, size = np.unique(indices,return_inverse=True,return_counts=True)
    if len(recordings) != 44 or len(indices) != 12146:
        raise ValueError('Wrong common native-scene recording map')
    scored, measures = {}, {}
    columns = {'official': 'score', **({'v2_without_EC': 'pdm_score'} if protocol == 'v2' else {})}
    for name in MODELS:
        report = validated_score(complete,name,ex['models'][name]['predictions']['sha256'],protocol)
        frame = per_scene(destination,accepted,name)
        if not frame.index.equals(reference.index):
            raise ValueError('Unequal source recordings or test actions')
        measures[name] = {k: 100*frame[col].to_numpy() for k,col in columns.items()}
        if abs(measures[name]['official'].mean()-report['value']) > 1e-9:
            raise ValueError('Native aggregate does not equal its paired rows')
        scored[name] = {**report,**{k:float(v.mean()) for k,v in measures[name].items()}}
    samples = np.random.default_rng(271598).multinomial(len(recordings),np.full(len(recordings),1/len(recordings)),size=10000)
    contrasts = {}
    for metric in columns:
        x = {k:v[metric] for k,v in measures.items()}
        span = {str(n): x[f'student-{n}']-x[f'teacher-{n}'] for n in SIZE}
        alternatives = {'student_minus_teacher_at_5120': span['5120'], 'student_minus_teacher_at_72075':span['72075'],
                        'alignment_by_scale_interaction': span['72075']-span['5120'],
                        **{f'{t}_72075_minus_5120':x[f'{t}-72075']-x[f'{t}-5120'] for t in LABEL}}
        contrasts[metric] = {}
        for label, difference in alternatives.items():
            distribution=(samples @ np.bincount(membership,weights=difference))/(samples @ size)
            contrasts[metric][label]={'difference':float(difference.mean()),'ci95':np.quantile(distribution,[.025,.975]).tolist()}
    outcome={'seed':seed,'protocol':protocol,'native':bind(complete),'official_scenes':12146,'native_recordings':len(recordings),
             'scores':scored,'paired':contrasts,'no_ec_source':'official v2 one-stage PDM before two-frame aggregation' if protocol=='v2' else None}
    unchanged(home/(protocol+'-accepted.json'),outcome)
    print(outcome,flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','train','launch','export','v1','v2'))
    parser.add_argument('--seed',type=int,default=SEED)
    parser.add_argument('--label',choices=LABEL)
    parser.add_argument('--size',choices=SIZE,type=int)
    parser.add_argument('--smoke',action='store_true')
    options=parser.parse_args()
    if options.action=='prepare':
        prepare()
    elif options.action=='train':
        train(options.label,options.size,options.seed,options.smoke)
    elif options.action in ('v1','v2'):
        native(options.seed,options.action)
    else:
        {'launch':launch,'export':export}[options.action](options.seed)
