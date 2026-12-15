"""Audit the final six-proposal HUG run against its strong, matched native controls."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from anchor_explore import OLD, TASK, digest, read, unchanged
from bc_expand import bind
import ensemble_hug
import ensemble_hug_exploratory_full as trial
import hug_native_quality as quality
from hug_search import RUNTIME


NAME = trial.NAME
CONTROLS = ('anchor-bc-mean-joint-a33', 'anchor-bc-mean-pure-control', 'expert')
PREVIOUS = quality.ROOT / 'paired.json'
PANEL16 = OLD / 'hug-panel.json'
OUTPUT = trial.ROOT / 'paired-sensitivity-and-quality.json'


def run():
    path = Path(ensemble_hug.anchor_hug.hug.simulator_run.POPULATION)
    roster = read(path)
    tokens = [r['scenario_id'] for r in roster]
    first = read(PANEL16)['scenes']
    second = ensemble_hug.anchor_hug.roster()
    panel32 = {r['scenario_id'] for r in second}
    selected = {r['reconstruction'] for r in second}
    any_selected = selected | {r['reconstruction'] for r in first}
    if (len(set(tokens)), len(panel32), len(selected), len(any_selected)) != (436, 32, 32, 48):
        raise ValueError('Unexpected original reconstruction split for selection sensitivity')
    groups = {'full': tokens,
              'same_32_from_full_run': [x for x in tokens if x in panel32],
              'remaining_404_scenes': [x for x in tokens if x not in panel32],
              'outside_all_32_selection_reconstructions': [r['scenario_id'] for r in roster if r['reconstruction'] not in selected],
              'outside_both_16_and_32_selection_reconstructions': [r['scenario_id'] for r in roster if r['reconstruction'] not in any_selected]}
    datasets = defaultdict(list)
    for row in roster:
        datasets[row['dataset']].append(row['scenario_id'])
    groups.update(datasets)
    prior = read(PREVIOUS)
    previous_rows = TASK / prior['per_episode_details']['path']
    rows = read(previous_rows)['actual_scenes']
    old_pair = trial.ROOT / 'paired-full.json'
    paired = read(old_pair)
    if prior['per_episode_details'] != bind(previous_rows):
        raise ValueError('The previous original BC native quality ledger changed')
    with ThreadPoolExecutor(10) as workers:
        rows[NAME] = {token: just for _, token, just in workers.map(quality.actual, ((NAME, t) for t in tokens))}
    stamps = {}
    for name in (NAME, *CONTROLS):
        complete = RUNTIME / name / 'full/complete.json'
        protocol = complete.with_name('protocol.json')
        if set(rows[name]) != set(tokens) or bind(complete) != paired['native'][name]:
            raise ValueError('Full quality audit uses different native episodes')
        if name != NAME and (prior['native'][name]['native'], prior['native'][name]['protocol']) != (bind(complete), bind(protocol)):
            raise ValueError('The frozen baseline quality computation was a different native run')
        stamps[name] = {'native': bind(complete), 'protocol': bind(protocol)}
    terms = {c: {} for c in CONTROLS}
    equal = ('first', 'reconstruction', 'controller', 'scenario', 'seed', 'session_seed')
    max_error = 0.
    for t in tokens:
        test = rows[NAME][t]
        for c in CONTROLS:
            ref = rows[c][t]
            if any(test['identity'][k] != ref['identity'][k] for k in equal):
                raise ValueError('Matched HD comparison must start from the same actual scenario inputs')
            terms[c][t], errors = quality.differences(test, ref)
            max_error = max(max_error, *errors)
    with patch.multiple(quality, MAIN=NAME, CONTROLS=CONTROLS):
        scored = {k: quality.split_summary(ids, rows, terms) for k, ids in groups.items()}
    for c in CONTROLS:
        for k,n in (('full','full'),('remaining_404_scenes','outside_panel_404')):
            h = scored[k]['B_minus'][c]['HD']
            known = paired['matched'][n]['ensemble_minus'][c]
            if abs(h['delta']-known['difference']) > 1e-11 or max(abs(a-b) for a,b in zip(h['reconstruction_ci95'],known['ci95'],strict=True)) > 1e-11:
                raise ValueError('Quality accounting did not recover the original paired native HD')
    max_ticks = {k: max(q['errors'][k] for name in (NAME, *CONTROLS) for q in rows[name].values()) for k in rows[NAME][tokens[0]]['errors']}
    next_rows = OUTPUT.with_name('ensemble-native-quality-new-arm-episodes.json')
    unchanged(next_rows,rows[NAME])
    checks = {'maximum_pair_reconstruction_error': max_error, 'per_tick_checks': max_ticks}
    unchanged(OUTPUT, {'controller': quality.CONTROLLER, 'native': stamps, 'original_full_pairing': bind(old_pair),
                       'first_selection_panel': bind(PANEL16), 'later_selection_panel': bind(ensemble_hug.anchor_hug.ROSTER),
                       'same_baseline_quality_archive': bind(PREVIOUS), 'new_arm_episodes': bind(next_rows),
                       'coverage': {k: len(v) for k,v in groups.items()}, 'checks': checks,
                       'interpretation': 'Observed episode HD arithmetic with reconstruction-cluster intervals. Separate post-hoc selection sensitivity for two fixed panels.',
                       'groups': scored})
    for k in ('full','remaining_404_scenes','outside_all_32_selection_reconstructions','outside_both_16_and_32_selection_reconstructions'):
        print(k,scored[k],flush=True)


if __name__ == '__main__':
    run()
