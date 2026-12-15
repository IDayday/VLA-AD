"""Reconstruct frozen TRAIN_VALID teachers and replay actual deployed students."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
from time import monotonic
from uuid import uuid4

import numpy as np
import torch

from direct_actor import DirectActor, coordinates
from onpolicy_geometry import CONTROL_LIMIT, PHYSICAL_UNIT, FrozenCenter
from onpolicy_panel import corpus
from score_pack import digest, encode, write_bytes
import score_candidates as candidates
import score_navsim as native

TASK = Path(__file__).resolve().parents[1]
PACK = TASK / 'runtime/onpolicy-main-16384-packed'
ORIGINAL_MENU = TASK / 'runtime/onpolicy-main-16384/complete.json'
RECIPE = TASK / 'config/local-return-grid.json'
RUNS = TASK / 'runs/local-return-grid'
METHODS = ('endpoint', 'partial', 'all_best', 'half_target', 'wrong_half', 'weighted', 'native_levels')
OTHER = ('partial_p25', 'partial_p75', 'min_half', 'native_single', 'weighted_cold')
COMMANDS = ('actual', 'teacher', 'half_supported', 'half_exact', 'other_axis', 'beta_projection', 'parent_endpoint', 'nominal_best')
SCORES = {'v1': 'score', 'v2': 'score_no_ec'}
AXES = np.arange(1, 49).reshape(8, 3, 2)
EPS = 1e-6


def read(path):
    return json.loads(Path(path).read_bytes())


def local(path):
    path = Path(path).resolve()
    for name in ('runtime', 'records'):
        base = TASK / name
        if path.is_relative_to(base) and path != base and path.relative_to(base).parts[0].startswith('student-attainment'):
            return path
    raise ValueError('Use runtime/student-attainment* or records/student-attainment* in this task')


def finish(out, result):
    write_bytes(out / 'complete.json', encode(result))


def refs(*paths):
    return {str(p): digest(p) for p in paths}


def model_specs(methods, pack_hash):
    recipe = read(RECIPE)
    checked = {}
    initial = TASK / recipe['common']['init']
    start_sha = digest(initial)
    for method in methods:
        for seed in ('s1', 's2'):
            name = f'{method}-{seed}'
            trial = next(item for item in recipe['trials'] if item['name'] == name)
            expected = {**recipe['common'], **trial}
            root = RUNS / name
            complete = read(root / 'complete.json')
            if (complete['status'], complete['steps'], complete['config'], complete['recipe_sha256'],
                complete['initial_sha256'], complete['data']['primary_panel_sha256'], complete['train_rows']) != (
                    'complete', 3200, expected, digest(RECIPE), start_sha, pack_hash, 14852):
                raise ValueError(f'Incomplete or different registered training run: {name}')
            for source, sha in complete['input_source_sha256'].items():
                if digest(TASK / 'src' / source) != sha:
                    raise ValueError(f'Training source changed: {source}')
            weight = root / 'weights.pt'
            sha = digest(weight)
            if complete['weights_sha256'] != sha:
                raise ValueError(f'Weights changed: {name}')
            checked[name] = {'config': expected, 'checkpoint': str(weight), 'checkpoint_sha256': sha,
                             'receipt_sha256': digest(root / 'complete.json'), 'fit_token_sha256': complete['train_token_sha256']}
    return initial, start_sha, checked


def original_mask(symmetric):
    return np.column_stack((np.ones(len(symmetric), dtype=np.bool_),
                            np.repeat(symmetric[:, :8, :, None], 2, axis=-1).reshape(len(symmetric), 48)))


def choose(config, q, masks, distances):
    """Keep the frozen local_return_train.prepare choices, float32 and tie rule."""
    method = config['method']
    end = np.r_[0, AXES[:, 1:, :].ravel()]
    half = np.r_[0, AXES[:, :2, :].ravel()]
    sham = np.r_[0, AXES[np.roll(np.arange(8), 3), :2, :].ravel()]
    if method in ('all_best', 'native_levels', 'native_single', 'weighted'):
        value, choices, allow = q, np.arange(49), masks
    else:
        choices, allow = end, masks[:, end] & masks[:, half]
        half_q = np.where(masks[:, sham], q[:, sham], q[:, :1]) if method == 'wrong_half' else q[:, half]
        weight = config['half_probability']
        value = np.minimum(q[:, end], half_q) if method == 'min_half' else (1-weight)*q[:, end] + weight*half_q
    maxima = np.where(allow, value, -np.inf).max(axis=1, keepdims=True)
    tie = allow & (value >= maxima - 1e-7)
    selected = np.where(tie, distances[:, choices], np.inf).argmin(axis=1)
    return choices[selected], half[selected] if method == 'half_target' else choices[selected]


def physical(raw):
    return np.tanh(raw.astype(np.float64)) * CONTROL_LIMIT / PHYSICAL_UNIT


def integrate(state, control):
    normalized = control * PHYSICAL_UNIT / CONTROL_LIMIT
    saturation = np.count_nonzero(np.abs(normalized) >= 1-1e-7, axis=(-2, -1))
    raw = np.arctanh(np.clip(normalized, -1+1e-7, 1-1e-7)).astype(np.float32)
    with torch.inference_mode():
        pose = DirectActor.integrate(torch.from_numpy(np.ascontiguousarray(state)), torch.from_numpy(raw)).numpy()
    return pose, physical(raw), saturation


def geometry(delta, teacher):
    size = np.linalg.norm(delta, axis=-1)
    magnitude = np.linalg.norm(teacher, axis=-1)
    valid = magnitude > EPS
    value = np.divide(np.sum(delta * teacher, axis=-1), magnitude**2,
                      out=np.full(len(delta), np.nan), where=valid)
    residual = np.where(valid, np.linalg.norm(delta - value[:, None]*teacher, axis=-1), np.nan)
    return value, residual, size, magnitude


def phi(poses):
    with torch.inference_mode():
        return coordinates(torch.from_numpy(np.ascontiguousarray(poses))).numpy().astype(np.float64)


def wrong_axis(base, change, nominal_slot, basis, axes, signs):
    desired = np.sqrt(np.mean(np.sum(change**2, axis=-1), axis=-1))
    # Same deterministic axis swap as the training sham, at matched physical length.
    source_axis = axes[nominal_slot]
    alternative = (source_axis - 3) % 8
    direction = basis[alternative] * np.where(signs[nominal_slot] != 0, signs[nominal_slot], 1)[:, None, None]
    lo, hi = np.zeros(len(base)), np.full(len(base), 32.)
    bound = (1.-1e-7) * CONTROL_LIMIT / PHYSICAL_UNIT
    for _ in range(26):
        middle = (lo + hi)/2
        delta = np.clip(base+middle[:, None, None]*direction, -bound, bound)-base
        length = np.sqrt(np.mean(np.sum(delta**2, axis=-1), axis=-1))
        small = length < desired
        lo, hi = np.where(small, middle, lo), np.where(small, hi, middle)
    return base + np.where(desired > EPS, hi, 0.)[:, None, None]*direction


def panel_arrays(limit):
    receipt = read(PACK / 'complete.json')
    packed = PACK / 'panel.npz'
    menu = read(ORIGINAL_MENU)
    if (receipt['population'], receipt['purpose'], receipt['scene_splits'], receipt['panel_sha256'], receipt['sources_sha256']['menu_plan']) != (
            'TRAIN', 'primary_generator', {'TRAIN_FIT': 14852, 'TRAIN_VALID': 1532}, digest(packed), digest(ORIGINAL_MENU)):
        raise ValueError('Unexpected on-policy packed panel or identity')
    with np.load(packed, allow_pickle=False) as arc:
        split = arc['split']; sessions = arc['sessions']; valid = split == 'TRAIN_VALID'; fit = split == 'TRAIN_FIT'
        if valid.sum() != 1532 or fit.sum() != 14852 or set(sessions[valid]) & set(sessions[fit]):
            raise ValueError('TRAIN_VALID must be completely disjoint by recording session')
        indices = np.flatnonzero(valid)
        if limit:
            first = {session: index for index, session in reversed(list(zip(indices, sessions[valid], strict=True)))}
            indices = np.asarray(sorted(first.values())[:limit])
        keys = ('tokens', 'sessions', 'logs', 'index', 'corpus_row', 'aux', 'sample_rank', 'poses', 'control',
                'returns_by_protocol', 'phi_distance', 'symmetric_effective', 'same_information_train_mask')
        arrays = {key: arc[key][indices] for key in keys}
        arrays.update({key: arc[key] for key in ('axis_id', 'sign', 'radius', 'role', 'axis_basis')})
        verified_mask = original_mask(arc['symmetric_effective'][fit])
        if not np.array_equal(verified_mask, arc['same_information_train_mask'][fit, :49]) or arrays['same_information_train_mask'].any():
            raise ValueError('The original shared-information rule changed or touched VALID')
        q_fit = arc['returns_by_protocol'][fit, :49].astype(np.float32)
        dist_fit = arc['phi_distance'][fit, :49].astype(np.float32)
        token_sha = hashlib.sha256(arc['tokens'][fit].tobytes()).hexdigest()
    return receipt, menu, arrays, verified_mask, q_fit, dist_fit, token_sha


def predict(checkpoint, data, indices):
    policy = FrozenCenter(checkpoint, 'cpu')
    try:
        pairs = [policy.one(*(data[key][index] for key in ('z', 'mask', 'aux')))[:2] for index in indices]
    finally:
        policy.close()
    plans, controls = map(np.stack, zip(*pairs, strict=True))
    return plans, controls


def teacher_geometry(arrays, models, student, controls):
    n, k = student.shape[:2]
    indices = np.arange(n)
    p = arrays['poses'][:, :49]; raw = arrays['control'][:, :49]
    q = arrays['returns_by_protocol'][:, :49].astype(np.float32)
    masks = original_mask(arrays['symmetric_effective'])
    distances = arrays['phi_distance'][:, :49].astype(np.float32)
    state = arrays['aux']; base = physical(raw[:, 0]); p0 = p[:, 0]; phi0 = phi(p0)
    output = {'plans': [], 'physical_controls': [], 'teacher_slots': [], 'parent_slots': [], 'supported_half_slots': [],
              'projection': [], 'other_axis_relative_length_error': [], 'clip_counts': [], 'teacher_weights': [],
              'projection_beta_phi_parent': [], 'projection_beta_physical_parent': []}
    for col, item in enumerate(models.values()):
        cfg = item['config']; utility = cfg['v1_weight']*q[..., 0]+(1-cfg['v1_weight'])*q[..., 1]
        parent, slot = choose(cfg, utility, masks, distances)
        w = np.zeros_like(utility)
        w[indices, slot] = 1.
        target_act = p[indices, slot]
        target_ctl = physical(raw[indices, slot])
        nominal = slot.copy()
        if cfg['method'] == 'weighted':
            # Expected imitation loss is not a one-point teacher. This centroid is diagnostic.
            logit = np.where(masks, utility/cfg['weight_temperature'], -np.inf)
            w = np.exp(logit-logit.max(axis=1, keepdims=True)); w /= w.sum(axis=1, keepdims=True)
            target_ctl = np.einsum('ni,nijk->njk', w.astype(np.float64), physical(raw))
            target_act, target_ctl, _ = integrate(state, target_ctl)
            slot = np.full(n, -1)
        d = target_ctl-base
        actual = physical(controls[:, col+1]); delta = actual-base
        beta_u = geometry((delta/np.sqrt(8)).reshape(n, -1), (d/np.sqrt(8)).reshape(n, -1))
        beta_phi = geometry(phi(student[:, col+1])-phi0, phi(target_act)-phi0)
        true_half, half_u, clip_half = integrate(state, base + .5*d)
        half_slots = np.full(n, -1, dtype=np.int64)
        for i, item_slot in enumerate(slot):
            if item_slot == 0:
                half_slots[i] = 0
            elif item_slot > 0:
                same = (arrays['axis_id'][:49] == arrays['axis_id'][item_slot]) & (arrays['sign'][:49] == arrays['sign'][item_slot])
                half_idx = np.flatnonzero(same & (arrays['radius'][:49] == .5*arrays['radius'][item_slot]))
                if len(half_idx) == 1:
                    half_slots[i] = half_idx[0]
        known = half_slots >= 0
        supported = true_half.copy(); supported[known] = p[indices[known], half_slots[known]]
        supported_u = half_u.copy(); supported_u[known] = physical(raw[indices[known], half_slots[known]])
        wrong, wrong_u, clip_wrong = integrate(state, wrong_axis(base, .5*d, nominal, arrays['axis_basis'], arrays['axis_id'], arrays['sign']))
        projected, projected_u, clip_proj = integrate(state, base + np.clip(np.nan_to_num(beta_u[0]), 0, 1)[:, None, None]*d)
        zero = beta_u[3] <= EPS
        for pp, uu in ((true_half, half_u), (supported, supported_u), (wrong, wrong_u), (projected, projected_u)):
            pp[zero] = p0[zero]
            uu[zero] = base[zero]
        off_end = np.isfinite(beta_u[0]) & (beta_u[0] >= 1)
        off_start = np.isfinite(beta_u[0]) & (beta_u[0] <= 0)
        projected[off_end], projected_u[off_end] = target_act[off_end], target_ctl[off_end]
        projected[off_start], projected_u[off_start] = p0[off_start], base[off_start]
        half_length = np.linalg.norm((half_u-base).reshape(n, -1), axis=1)
        axis_error = np.divide(np.linalg.norm((wrong_u-base).reshape(n, -1), axis=1) - half_length, half_length,
                               out=np.full(n, np.nan), where=half_length > EPS)
        output['plans'].append(np.stack((student[:, col+1], target_act, supported, true_half, wrong, projected, p[indices, parent], p[indices, nominal]), axis=1))
        output['physical_controls'].append(np.stack((actual, target_ctl, supported_u, half_u, wrong_u, projected_u,
                                                      physical(raw[indices, parent]), physical(raw[indices, nominal])), axis=1))
        for key, value in [('teacher_slots', slot), ('parent_slots', parent), ('supported_half_slots', half_slots),
                           ('projection', np.stack((np.column_stack(beta_phi), np.column_stack(beta_u)), axis=1)),
                           ('other_axis_relative_length_error', axis_error), ('clip_counts', np.stack((clip_half, clip_wrong, clip_proj), axis=1)),
                           ('teacher_weights', w), ('projection_beta_phi_parent', geometry(phi(student[:, col+1])-phi0, phi(p[indices, parent])-phi0)[0]),
                           ('projection_beta_physical_parent', geometry(delta.reshape(n,-1), (physical(raw[indices,parent])-base).reshape(n,-1))[0])]:
            output[key].append(value)
    return {key: np.stack(value, axis=1) for key, value in output.items()}


def dedup(initial, plans):
    unique, offsets, lookup = [], [0], []
    for baseline, commands in zip(initial, plans, strict=True):
        all_plans = np.concatenate((baseline[None], commands.reshape(-1, 8, 3)))
        ids, seen = [], {}
        for pose in all_plans:
            key = np.where(pose == 0, 0., pose).astype(np.float32).tobytes()
            if key not in seen:
                seen[key] = len(unique)
                unique.append(pose)
            ids.append(seen[key])
        offsets.append(len(unique)); lookup.append(ids)
    return np.stack(unique), np.asarray(offsets), np.stack(lookup)


def prepare(args):
    start = monotonic()
    out = local(args.output)
    if out.exists() or (args.limit is not None and not 4 <= args.limit <= 13):
        raise ValueError('Fresh output and at least four distinct sessions for smoke')
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision('highest')
    receipt, menu, arrays, fit_mask, qfit, dfit, fit_sha = panel_arrays(args.limit)
    initial, start_sha, models = model_specs(args.methods or METHODS, receipt['panel_sha256'])
    if menu['device'] != 'cpu' or start_sha != menu['checkpoint_sha256']:
        raise ValueError('The panel origin and the frozen policy differ')
    for item in models.values():
        cfg = item['config']; q = cfg['v1_weight']*qfit[..., 0] + (1-cfg['v1_weight'])*qfit[..., 1]
        _, slot = choose(cfg, q, fit_mask, dfit)
        original = read(RUNS / cfg['name'] / 'complete.json')['data']
        gain = float(np.mean(q[np.arange(len(q)), slot] - q[:, 0]))
        if item['fit_token_sha256'] != fit_sha or abs(gain-original['end_native_gain']) > 1e-8 or float((slot==0).mean()) != original['fraction_picking_center']:
            raise ValueError(f'Exact teacher rule replay failed on registered aggregate for {cfg["name"]}')
    data, _ = corpus(); rows = arrays['corpus_row']
    for key, expected in [('token', 'tokens'), ('session', 'sessions'), ('log','logs'), ('index','index'), ('aux','aux')]:
        if not np.array_equal(data[key][rows], arrays[expected]):
            raise ValueError(f'Unmatched TRAIN observation column {key}')
    identity = hashlib.sha256()
    for row in rows:
        for key in ('z', 'mask', 'aux'):
            identity.update(np.ascontiguousarray(data[key][row]).tobytes())
    outcomes = [predict(checkpoint, data, rows) for checkpoint in [initial, *(item['checkpoint'] for item in models.values())]]
    student, control = [np.stack(items, axis=1) for items in zip(*outcomes, strict=True)]
    origin_error = float(np.max(np.abs(student[:, 0] - arrays['poses'][:, 0])))
    origin_uerror = float(np.max(np.abs(control[:, 0] - arrays['control'][:, 0])))
    if max(origin_error, origin_uerror) > 1e-6:
        raise ValueError(f'Frozen centre failed exact-device replay: {origin_error}, {origin_uerror}')
    output = teacher_geometry(arrays, models, student, control)
    unique, offsets, lookup = dedup(student[:, 0], output['plans'])
    payload = {**arrays, **output, 'initial_poses': student[:, 0], 'raw_student_controls': control,
               'arm_names': np.asarray(list(models)), 'command_names': np.asarray(COMMANDS),
               'unique_poses': unique, 'offsets': offsets, 'candidate_map': lookup}
    staging = out.with_name(f'{out.name}-pending-{uuid4().hex}'); staging.mkdir(parents=True)
    with (staging / 'menu.npz').open('xb') as file:
        np.savez(file, **payload)
    finish(staging, {'status':'ready_train_valid', 'population':'TRAIN_VALID', 'smoke': args.limit is not None,
                     'rows': len(rows), 'recording_sessions': dict(Counter(map(str, arrays['sessions']))),
                     'input_tensor_bytes_sha256': identity.hexdigest(), 'initial_sha256': start_sha,
                     'initial_pose_max_error': origin_error, 'initial_control_max_error': origin_uerror,
                     'weights': models, 'torch': torch.__version__, 'device':'cpu',
                     'input_refs': refs(RECIPE, PACK / 'complete.json', ORIGINAL_MENU, native.BINDING,
                                        TASK/'src/student_attainment.py', TASK/'src/score_candidates.py'),
                     'panel_sha256':receipt['panel_sha256'], 'menu_sha256':digest(staging/'menu.npz'),
                     'unique_candidate_count':len(unique), 'student_arms':list(models), 'wall_s':monotonic()-start})
    staging.rename(out)
    print(f'TRAIN_VALID {len(rows)} scenes, {len(models)} students, {len(unique)} distinct commands', flush=True)


def official_scene(job):
    token, case, poses, required, verify_all = job
    start = monotonic()
    cache = candidates.engine.get_cache(case)
    scores = candidates.engine.score_batch(cache, poses, 64)
    to_verify = np.arange(len(poses)) if verify_all else required
    reference = candidates.engine.score_singletons(candidates.engine.get_cache(case), poses[to_verify])
    err = np.max(np.abs(reference-scores[to_verify]), axis=0)
    if not np.isfinite(scores).all() or not np.isfinite(err).all() or err.max() >= 1e-6:
        raise ValueError(f'Real singleton parity failed for {token}, per metric {err}')
    scores[to_verify] = reference
    return scores, {'token': token, 'unique':len(poses), 'verified_singletons':len(to_verify),
                    'real_policy_singletons':len(required), 'wall_s':monotonic()-start, 'max_error':err.tolist()}


def load_menu(path):
    path = local(path)
    meta = read(path/'complete.json')
    if meta['status'] != 'ready_train_valid' or meta['menu_sha256'] != digest(path/'menu.npz'):
        raise ValueError('Incomplete or altered TRAIN_VALID menu')
    return path, meta, np.load(path/'menu.npz', allow_pickle=False)


def score(args):
    start = monotonic(); out = local(args.output)
    if not 1 <= args.workers <= len(os.sched_getaffinity(0)) or out.exists():
        raise ValueError('Need a fresh output and an available CPU allocation')
    source, meta, _arc = load_menu(args.input)
    with _arc as arc:
        tokens, logs, poses, offsets, lookup = (arc[key] for key in ('tokens','logs','unique_poses','offsets','candidate_map'))
    cases = native.load_cohort(native.BINDING.read_bytes(), 'TRAIN')
    if set(tokens)-cases.keys() or any(cases[str(t)]['log_name'] != l for t,l in zip(tokens,logs,strict=True)):
        raise ValueError('A TRAIN_VALID scoring cache is missing or misaligned')
    out.mkdir(parents=True)
    engine = candidates.CandidateScorer(native.VERSION[args.protocol], out)
    candidates.engine = engine
    names = engine.names
    required = lookup[:, np.r_[0, 1+len(COMMANDS)*np.arange(len(meta['student_arms']))]]
    jobs = [(str(t), cases[str(t)], poses[lo:hi], np.unique(required[i])-lo, meta['smoke'] or args.verify_all)
            for i,(t,lo,hi) in enumerate(zip(tokens,offsets[:-1],offsets[1:],strict=True))]
    if args.workers == 1:
        result = list(map(official_scene, jobs))
    else:
        with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context('fork')) as pool:
            result = list(pool.map(official_scene, jobs, chunksize=2))
    values = np.concatenate([row[0] for row in result]); details = [row[1] for row in result]
    with (out/'scores.npz').open('xb') as handle:
        np.savez(handle, tokens=tokens, offsets=offsets, candidate_map=lookup, values=values, metric_names=names)
    write_bytes(out/'per-scene.jsonl', b''.join(encode(item) for item in details))
    finish(out, {'status':'scored_train_valid','protocol':args.protocol,'rows':len(tokens),'unique':len(values),
                 'source_menu_receipt_sha256':digest(source/'complete.json'), 'menu_sha256':meta['menu_sha256'],
                 'scores_sha256':digest(out/'scores.npz'),'per_scene_sha256':digest(out/'per-scene.jsonl'),
                 'metric_names':names, 'verified_singletons':sum(row['verified_singletons'] for row in details),
                 'real_policy_singletons':sum(row['real_policy_singletons'] for row in details),
                 'max_error_by_metric':dict(zip(names, np.max([row['max_error'] for row in details],axis=0).tolist(),strict=True)),
                 'wall_s':monotonic()-start,'worker_s':sum(row['wall_s'] for row in details)})


def main():
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--output',type=Path,required=True); prep.add_argument('--limit',type=int)
    prep.add_argument('--threads',type=int,default=1)
    prep.add_argument('--methods',choices=(*METHODS,*OTHER),nargs='+')
    run=sub.add_parser('score')
    run.add_argument('--input',type=Path,required=True); run.add_argument('--output',type=Path,required=True)
    run.add_argument('--protocol',choices=SCORES,required=True); run.add_argument('--workers',type=int,default=1)
    run.add_argument('--verify-all',action='store_true')
    args=p.parse_args(); {'prepare':prepare,'score':score}[args.command](args)


if __name__=='__main__':
    main()
