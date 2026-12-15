"""Test one frozen recovery command on the original true shifted source cohort."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib.util import module_from_spec, spec_from_file_location
import lzma
import multiprocessing
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from offset_native_action_labels import BANK, BASE, ROLE, inputs, signed
from offset_native_cache import OUT, SOURCE, bind, json_sha, model_inputs, play, runtime
from offset_native_expanded import num_correct_camera_capture, observation_memmap
from gtrs_teacher_source import read, verify, write
from source_clearance_screen import recording_bootstrap


RECOVERY = 'recorded-recovery-mean'
REFERENCE = SOURCE / 'policies' / RECOVERY / 'hug-entry.json'
ROOT = OUT / 'recorded-recovery-fourth'
ARM = (*BANK, RECOVERY)
EVENTS = ('no_at_fault_collisions', 'drivable_area_compliance',
          'time_to_collision_within_bound', 'driving_direction_compliance', 'traffic_light_compliance')
_SETTINGS = None


def deploy():
    torch.set_num_threads(1)
    cfg = read(REFERENCE)
    if cfg['kind'] != 'custom' or cfg['method'] != RECOVERY:
        raise ValueError('The already frozen recovery deployment changed')
    plugin, weights = (Path(cfg[k]) for k in ('plugin', 'weights'))
    for k, path in (('plugin', plugin), ('weights', weights)):
        verify(path, cfg[f'{k}_sha256'])
    spec = spec_from_file_location('exact_preexisting_source_recovery', plugin)
    actor = module_from_spec(spec)
    spec.loader.exec_module(actor)
    return actor.load_policy(weights, 'cpu')


def collect(role, limit):
    _, records, ids = inputs(role)
    home = OUT / role
    before = home / 'accepted.json'
    proof = read(before)
    if proof['population'] != len(ids) or proof['native_pair_succeeded'] != len(ids) or proof['failed_exact_pair']:
        raise ValueError(f'{role} native comparison membership is incomplete')
    rows = [read(signed(row)) for row in proof['rows']]
    if [r['source_index'] for r in rows] != ids:
        raise ValueError('Changed fixed native pilot cohort ordering')
    source_capture = num_correct_camera_capture(role)
    observations = observation_memmap(role)
    before_forecast = read(signed(proof['actor_forecasts']))
    forecasts = np.load(signed(before_forecast['commands']), allow_pickle=False)
    try:
        if forecasts['indices'].tolist() != ids:
            raise ValueError('The original actual command order did not match the pilot')
        previous = np.stack([forecasts[k][:, 1] for k in BANK], axis=1)
    finally:
        forecasts.close()
    actor = deploy()
    out = []
    for slot, (i, row) in enumerate(zip(ids[:limit], rows[:limit], strict=True)):
        capture = records[i]
        bound = before_forecast['exact_observation_binding'][slot]
        original = row['states']['moved']
        if (capture['moved']['token'] != row['real_offset'] or capture['recording'] != row['recording']
                or original['source_frame_type'] != 'SYNTHETIC'
                or original['real_source_token'] != row['real_offset']
                or capture['initial_states'][1]['timestamp'] != original['absolute_t0_us']
                or bound['sides']['moved']['image_front_sha256'] != capture['front_sha'][1]):
            raise ValueError('Source true observation has changed')
        old = row['policy_scores']['moved']
        if any(old[k]['same_local_input_command_sha256'] != json_sha(p.tolist())
               for k, p in zip(BANK, previous[slot], strict=True)):
            raise ValueError('A reused original score corresponds to another issued command')
        command = actor(*model_inputs(observations, i, 'moved'))[0].numpy()
        if command.shape != (8, 3) or not np.isfinite(command).all():
            raise ValueError('The same frozen program returned an invalid command')
        source = {'capture_receipt': bind(source_capture), 'source_index': i, 'recording': row['recording'],
                  'moved_token': row['real_offset'], 'clean_token': row['real_parent'],
                  'camera_front_sha256': capture['front_sha'][1], 'source_t0_us': original['absolute_t0_us'],
                  'cache': original['exact_cache'], 'old_native_row': proof['rows'][slot],
                  'command_sha256': json_sha(command.tolist())}
        out.append((source, command, previous[slot, BANK.index(BASE)] if slot < 2 else None))
    return out, bind(before)


def setup():
    global _SETTINGS
    _SETTINGS = runtime()(2, navhard=True)


def score_case(job):
    source, command, baseline_check = job
    payload = lzma.decompress(signed(source['cache']).read_bytes())
    outcome = play(payload, command, _SETTINGS, skip_oracle=True, trace=False)
    if outcome['same_local_input_command_sha256'] != source['command_sha256']:
        raise ValueError('The native simulator saw a different recovery command')
    if baseline_check is not None:
        check = play(payload, baseline_check, _SETTINGS, skip_oracle=True, trace=False)
        expect = read(signed(source['old_native_row']))['policy_scores']['moved'][BASE]
        if check != expect:
            raise ValueError('Separate native run changed baseline with the same physical cache')
    return {**source, 'native_result': outcome, 'old_command_replay_exact': baseline_check is not None}


def metrics(rows):
    baseline = [read(signed(x['old_native_row']))['policy_scores']['moved'] for x in rows]
    candidates = [{**{k: old[k] for k in BANK}, RECOVERY: row['native_result']}
                  for old, row in zip(baseline, rows, strict=True)]
    scores = np.asarray([[entry[k]['source_Diagnostic_noEC'] for k in ARM] for entry in candidates])
    rank_three = scores[:, :3].argmax(1)
    index = np.arange(len(rows))
    best3 = scores[index, rank_three]
    best4 = scores.max(1)
    new = scores[:, -1]
    delta = (best4 - best3) * 100
    groups = np.asarray([r['recording'] for r in rows])
    supportive = new > best3 + 1e-10
    events = {}
    for k in EVENTS:
        states = np.asarray([[r[arm]['native_components'][k] for arm in ARM] for r in candidates])
        winner = states[index, rank_three] < 1.0
        before = states[:, BANK.index(BASE)] < 1.0
        recovery = states[:, -1] < 1.0
        events[k] = {'fixed_3BC_hard_violations': int(before.sum()),
                     'fixed_recovery_violations': int(recovery.sum()),
                     'best_3_violations': int(winner.sum()),
                     'best_4_violations_keep_old_on_ties': int(np.where(supportive, recovery, winner).sum()),
                     'strictly_higher_score_and_removes_violation_vs_best3': int((supportive & winner & ~recovery).sum()),
                     'strictly_higher_score_and_adds_violation_vs_best3': int((supportive & ~winner & recovery).sum()),
                     'recovery_removes_violation_from_every_original_command': int(((states[:, :3] < 1).all(1) & ~recovery).sum())}
    return {'scene_count': len(rows), 'native_paired_replays_exact': sum(x['old_command_replay_exact'] for x in rows),
            'mean_IDM_noEC_pp': dict(zip(ARM, (100*scores.mean(0)).tolist(), strict=True)),
            'fixed_recovery_vs_fixed_3BC_hard_pp': {
                'mean': float(100*np.mean(new-scores[:, BANK.index(BASE)])),
                **recording_bootstrap(100*(new-scores[:, BANK.index(BASE)]), groups)},
            'best_4_minus_best_3_pp': {'mean': float(delta.mean()), **recording_bootstrap(delta, groups)},
            'recovery_strictly_beats_all_three': int(supportive.sum()),
            'recovery_beats_all_three_by_gt_3pp': int((delta > 3).sum()),
            'recovery_beats_all_three_by_gt_10pp': int((delta > 10).sum()),
            'recovery_loses_to_best_3_by_gt_3pp': int(((best3-new) > .03).sum()),
            'events': events}


def evaluate(role, limit):
    start = monotonic()
    jobs, authority = collect(role, limit)
    folder = ROOT / role
    if limit is not None:
        folder = ROOT / f'{role}-engineering'
        setup()
        rows = list(map(score_case, jobs))
    else:
        with ProcessPoolExecutor(max_workers=min(12, len(os.sched_getaffinity(0))),
                                 mp_context=multiprocessing.get_context('spawn'), initializer=setup) as pool:
            rows = list(pool.map(score_case, jobs, chunksize=2))
    folder.mkdir(exist_ok=True, parents=True)
    file = folder / 'actual-commands.npz'
    with file.with_suffix('.pending').open('wb') as output:
        np.savez_compressed(output, source_index=np.asarray([r['source_index'] for r in rows]),
                           actual_se2=np.asarray([p for _, p, _ in jobs]))
    file.with_suffix('.pending').replace(file)
    summary = metrics(rows) if limit is None else {'scene_count': len(rows), 'all_checks_exact': True}
    receipt = {'role': role, 'elapsed_s': monotonic()-start, 'method': bind(REFERENCE),
               'existing_native_authority': authority, 'actual_commands': bind(file),
               'summary': summary, 'rows': rows, 'human_penalty_filter': False,
               'source_only': True, 'settings': 'Same native 0.1s PDM simulator and reactive IDM; no two-frame comfort.'}
    write(folder/'complete.json', receipt)
    print(role, summary, flush=True)


def report():
    paths = [ROOT/role/'complete.json' for role in ROLE]
    data = {x.parent.name: read(x) for x in paths}
    if any(data[role]['method'] != bind(REFERENCE) or data[role]['summary']['scene_count'] != size
           for role, size in zip(ROLE, (128, 64), strict=True)):
        raise ValueError('Missing the exact original two cohorts')
    logs = {role: {r['recording'] for r in d['rows']} for role, d in data.items()}
    if logs['fit'] & logs['design']:
        raise ValueError('Physical source recording overlap')
    result = {'summary': {role: d['summary'] for role, d in data.items()},
              'proof': {x.parent.name: bind(x) for x in paths},
              'exposure': 'FIT was available to train the frozen recovery actor. DESIGN is held from gradient fitting and was used for upstream source characterization.'}
    write(ROOT / 'complete.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('step', choices=('fit', 'design', 'summary'))
    cli.add_argument('--limit', type=int)
    args = cli.parse_args()
    if args.step == 'summary':
        report()
    else:
        evaluate(args.step, args.limit)
