"""Add one originally frozen recovery action to the same three early source cohorts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import lzma
import multiprocessing
import os
from time import monotonic

import numpy as np

from gtrs_teacher_source import read, write
from offset_native_action_labels import signed
from offset_native_cache import SCOPES, bind, json_sha, model_inputs, play, runtime
from offset_native_expanded import METRICS, ROOT, ROLES, ROSTER, extract, num_correct_camera_capture, observation_memmap, read_role
from offset_native_expanded_opportunity import measured
from offset_native_recorded_recovery import ARM, BANK, RECOVERY, REFERENCE, ROOT as PILOT, deploy
from source_clearance_screen import recording_bootstrap


_NATIVE = _ACTOR = _CAPTURES = None


def setup(role):
    global _NATIVE, _ACTOR, _CAPTURES
    _ACTOR = deploy()
    _NATIVE = runtime()(2, navhard=True)
    _CAPTURES = observation_memmap(role)


def one(job):
    i, row, native_proof, previous, prior = job
    bank = read(signed(native_proof))
    state = bank['cache_evidence']
    if (bank['moved_token'] != row['moved']['token'] or bank['recording'] != row['recording']
            or state['source_frame_type'] != 'SYNTHETIC' or not bank['explicit_no_human_filter']
            or bank['source_index'] != i or state['absolute_t0_us'] != row['initial_states'][1]['timestamp']
            or state['real_source_token'] != bank['moved_token']):
        raise ValueError('Incompatible true shifted receipt for exact fourth command')
    three = {k: json_sha(x.tolist()) for k, x in zip(BANK, previous[1], strict=True)}
    if three != bank['exact_issued_command_sha256']:
        raise ValueError('The original three shifted action hashes differ')
    new = np.stack([_ACTOR(*model_inputs(_CAPTURES, i, side))[0].numpy() for side in SCOPES])
    if new.shape != (2, 8, 3) or not np.isfinite(new).all():
        raise ValueError('Wrong shape or nonfinite value from the original fourth action')
    sha = json_sha(new[1].tolist())
    if prior is not None:
        old = prior['native_result']
        if prior['command_sha256'] != sha or prior['cache'] != state['exact_cache']:
            raise ValueError('The early pilot and expanded frozen actor or native caches disagree')
        recovery = old
    else:
        payload = lzma.decompress(signed(state['exact_cache']).read_bytes())
        recovery = play(payload, new[1], _NATIVE, skip_oracle=True, trace=False)
    if recovery['same_local_input_command_sha256'] != sha:
        raise ValueError('The reactive native evaluator received a different actual action')
    stamp = {'source_index': i, 'native_original_three': native_proof, 'moved_token': bank['moved_token'],
             'parent_token': bank['other_origin_token'], 'recording': bank['recording'],
             'source_t0_us': state['absolute_t0_us'], 'capture_front_hashes': row['front_sha'],
             'exact_moved_cache': state['exact_cache'], 'clean_command_sha256': json_sha(new[0].tolist()),
             'moved_command_sha256': sha, 'reused_identical_fourth_pilot': prior is not None,
             'realized_ego_states_sha256': recovery['actual_ego_states_sha256']}
    return new, extract({RECOVERY: recovery})[RECOVERY], stamp


def evaluate(role, limit):
    start = monotonic()
    capture = num_correct_camera_capture(role)
    role_inputs = read_role(role)
    selected = read(ROSTER)['full'][role]
    outside = ROOT/role/'early'
    authority = outside/'true/complete.json'
    native = read(authority)
    forecast = read(signed(selected['source_forecast']))
    if native['kind'] != 'true' or native['human_penalty_filter_for_this_comparison']:
        raise ValueError('Only correctly initialized offset-native labels are eligible')
    indices = np.asarray(selected['stages']['early'][:limit])
    with np.load(signed(forecast['array']), allow_pickle=False) as old:
        paths = np.array(old['actual_se2'][indices], copy=True)
    with np.load(signed(native['actual_label_array']), allow_pickle=False) as old:
        if (old['source_index'].tolist() != selected['stages']['early'] or old['metric_names'].tolist() != list(METRICS)
                or old['command_keys'].tolist() != list(BANK)):
            raise ValueError('Altered original three label ordering or causal population')
        scores = np.array(old['labels'][:limit], copy=True)
        valid = np.array(old['available'][:limit], copy=True)
    old_role = PILOT/role/'complete.json'
    prior = {v['source_index']: v for v in read(old_role)['rows']} if old_role.is_file() else {}
    rows = []
    for j, (i, keep) in enumerate(zip(indices, valid, strict=True)):
        if keep:
            row = role_inputs[i]
            proof = native['episode_receipts'][row['moved']['token']]
            rows.append((int(i), row, proof, paths[j], prior.get(i)))
    if limit is None:
        with ProcessPoolExecutor(max_workers=min(10, len(os.sched_getaffinity(0))), initializer=setup,
                                 initargs=(role,), mp_context=multiprocessing.get_context('spawn')) as pool:
            products = list(pool.map(one, rows, chunksize=3))
    else:
        setup(role)
        products = list(map(one, rows))
    commands = np.full((len(indices), 2, 4, 8, 3), np.nan, np.float32)
    commands[:, :, :3] = paths
    scores = np.concatenate((scores, np.full((len(indices), 1, len(METRICS)), np.nan)), axis=1)
    receipts = []
    for j, (new, score, stamp) in zip(np.flatnonzero(valid), products, strict=True):
        commands[j, :, -1] = new
        scores[j, -1] = score
        receipts.append(stamp)
    folder = outside / ('recovery-fourth' if limit is None else 'recovery-fourth-engineering')
    folder.mkdir(exist_ok=True)
    dst = folder/'labels.npz'
    with dst.with_suffix('.pending').open('wb') as stream:
        np.savez_compressed(stream, source_index=indices, available=valid, labels=scores, actual_se2=commands,
                            metric_names=np.asarray(METRICS), command_keys=np.asarray(ARM))
    dst.with_suffix('.pending').replace(dst)
    stats = None
    if limit is None:
        groups = np.asarray([r['recording'] for r in receipts])
        dist = scores[valid, :, 0]
        benefit = 100*(dist.max(1)-dist[:, :3].max(1))
        stats = {'three': measured(dist[:, :3], groups), 'four_minus_three_pp': {
            'mean': float(benefit.mean()), **recording_bootstrap(benefit, groups)},
            'increase_over_3_pp': int((benefit > 3).sum()), 'increase_over_10_pp': int((benefit > 10).sum())}
    write(folder/'complete.json', {'role': role, 'expected': len(indices), 'valid': int(valid.sum()),
          'authority_for_correct_three': bind(authority), 'registered_source': bind(ROSTER),
          'causal_captures': bind(capture), 'fixed_fourth': bind(REFERENCE), 'data': bind(dst),
          'observation_axes': list(SCOPES),
          'fourth_source_receipts': receipts, 'scope': 'moved cache native IDM noEC labels; commands for both states',
          'wrong_parent_labels': False, 'human_penalty_filter': False, 'elapsed_s': monotonic()-start,
          'metrics': stats})
    print(role, int(valid.sum()), len(indices), stats, flush=True)


def finalize():
    paths = {role: ROOT/role/'early/recovery-fourth/complete.json' for role in ROLES}
    folds = {role: read(p) for role, p in paths.items()}
    for role, r in folds.items():
        eligible = r['valid']
        with np.load(signed(r['data']), allow_pickle=False) as z:
            if (int(z['available'].sum()) != eligible or len(z['source_index']) != r['expected']
                    or z['command_keys'].tolist() != list(ARM)):
                raise ValueError(f'{role} exact action bank coverage differs')
    write(ROOT/'early-recovery-fourth-complete.json', {'data': {role: bind(p) for role, p in paths.items()},
          'input': 'same admissible exact source early cohorts with an originally frozen fourth action',
          'coverage': {role: r['valid'] for role, r in folds.items()},
          'metrics': {role: r['metrics'] for role, r in folds.items()}})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('role', choices=(*ROLES, 'finalize'))
    cli.add_argument('--limit', type=int)
    args = cli.parse_args()
    if args.role == 'finalize':
        finalize()
    else:
        evaluate(args.role, args.limit)
