"""Reconcile the final six-head B's score gap with original native events."""

import csv

from ensemble_final_navsafe import HOME, NAME, NATIVE_CASES, REFERENCE, SINGLE
from navsafe_expert_comparison import EXPERT_NAMES, ROOT, verify
from navsafe_hard_reference import OLD_NAMES
from navsafe_runner import read, sha, write
from submit_campaign import BASELINE
from ungated_navsafe_decomposition import differences, row_outcomes, summary


DEST = HOME/'matched-full-with-single'


def main():
    proof = read(DEST/'complete.json')
    if proof['scenes'] != 280 or proof['scored'] != 280 or sha(DEST/'paired-scenes.csv') != proof['csv']:
        raise ValueError('The complete matched official NavSafe 280 must have passed')
    lock = read(ROOT/'freeze.json')
    source = {r['token']: r for r in lock['rows']}
    for path in (HOME, REFERENCE):
        freeze = read(path/'freeze.json')
        if {k:v for k,v in lock.items() if k!='frozen_weights'} != {k:v for k,v in freeze.items() if k!='frozen_weights'}:
            raise ValueError('The causal source roster or physical inputs changed')
    exact = verify(HOME, NATIVE_CASES, (NAME,))
    original = verify(ROOT, OLD_NAMES, BASELINE)
    controls = {'winner':original, 'native-soft-mix':original, 'expert':verify(ROOT, EXPERT_NAMES, ('expert',)),
                SINGLE:verify(REFERENCE, NATIVE_CASES, (SINGLE,))}
    observations, output, native_residual = [], {}, {}
    for name, control in controls.items():
        if source.keys() != exact.keys() or source.keys() != control.keys():
            raise ValueError('Independent native rolling data must match all 280 source identities')
        rows = []
        for token, case in source.items():
            current, former = exact[token][NAME], control[token][name]
            if current['observed']['first'] != former['observed']['first']:
                raise ValueError(f'Physical first observations for {token}/{name} differ')
            new, baseline = row_outcomes(current), row_outcomes(former)
            rows.append({'scene':token, 'source_recording':case['source_recording'], 'reconstruction':case['log'],
                         'edited':case['edited'], 'reference':name, 'ungated':new, 'baseline':baseline,
                         'differences':differences(new, baseline)})
        output[name] = {}
        for scope, checked in (('full',rows), ('edited',[r for r in rows if r['edited']]),
                                ('unedited',[r for r in rows if not r['edited']])):
            s = summary(checked)
            s['native_means'][NAME] = s['native_means'].pop('ungated')
            for v in s['binary'].values():
                v['candidate_count'] = v.pop('ungated_count')
                v['candidate_only'] = v.pop('ungated_only')
            for pair in s['termination_pair_counts']:
                pair['candidate'] = pair.pop('ungated')
            output[name][scope] = s
        for arm, field in ((NAME,'ungated'),(name,'baseline')):
            residual = [row[field]['ds']-row[field]['route_completion_pct']*row[field]['penalty_multiplier'] for row in rows]
            native_residual[arm] = {'scenes_with_all_three_native_fields':len(residual),
                'absolute_error_at_most_0_001_points':sum(abs(x) <= .001 for x in residual),
                'mean_signed_points':sum(residual)/len(residual), 'max_absolute_points':max(map(abs,residual))}
        if abs(output[name]['full']['paired_mean_delta']['ds']-proof['pairwise'][name]['mean_delta']) > 1e-9:
            raise ValueError('Progress and penalty decomposition must reconcile with the official Native DS gap')
        observations.extend(rows)
    data = DEST/'native-score-decomposition-scenes.csv'
    def format_row(row):
        result = {k:row[k] for k in ('scene','source_recording','reconstruction','edited','reference')}
        for field, alias in (('ungated','candidate'),('baseline','baseline'),('differences','difference')):
            result.update({f'{alias}_{k}':v for k,v in row[field].items()})
        return result
    with data.with_suffix('.pending').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(format_row(observations[0])))
        writer.writeheader()
        writer.writerows(map(format_row,observations))
    data.with_suffix('.pending').replace(data)
    write(DEST/'native-score-decomposition.json', {'scope':280, 'candidate':NAME,
          'official_native_pairing':sha(DEST/'complete.json'), 'native_type':'score accounting from independent real rollouts',
          'formula':'Symmetric averaging of route-completion and penalty-factor contributions, retaining native rounding residual.',
          'per_scene_sha256':sha(data), 'comparisons':output, 'native_product_residual_by_arm':native_residual})
    for name, results in output.items():
        print(name, results['full']['paired_mean_delta'], flush=True)


if __name__ == '__main__':
    main()
