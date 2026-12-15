"""Independently check frozen TUNE/budget choices; never reads updated-policy TEST."""
from b22_common_v1 import *
import argparse, math


def expected_choice(rows, baseline, include_E0):
    choices = list(rows)
    if include_E0:
        choices.append(dict(update=0, ePDMS=baseline, weights=None, cumulative_construction_GPU_hours=0.))
    return min(choices, key=lambda r:(-r['ePDMS'],r.get('cumulative_construction_GPU_hours',float('inf')),r['update']))


def audit(group):
    import numpy as np
    source = ROOT/'selection'/group/'FINAL_SELECTION_V1.json'
    out = ROOT/'acceptance'/group/'FROZEN_SELECTION_INDEPENDENT_V1.json'
    if not source.exists() or out.exists():
        return
    final = read(source)
    assert final['all_prescribed_full_TUNE_accepted'] and not final['TEST_used_for_selection']
    assert final['status'] == 'FROZEN_B22_BUDGET_AND_SUFFICIENT_REPRESENTATIVES'
    curve_source = final['full_TUNE_curve']
    assert sha(curve_source['path']) == curve_source['sha256']
    curve = read(curve_source['path'])['rows']
    assert curve == sorted(curve,key=lambda r:r['update']) and len({r['update'] for r in curve}) == len(curve)
    meta = read(ROOT/'manifests/DATA_V2.json')
    cfg = read(ROOT/'configs'/group/'FORMAL_V1.json')
    expected = set(cfg['checkpoints'])|set(range(cfg['updates_per_epoch'],curve[-1]['update']+1,cfg['updates_per_epoch']))
    expected = {u for u in expected if u <= curve[-1]['update']}
    assert expected == {r['update'] for r in curve}
    for row in curve:
        proof = row['TUNE']
        assert sha(proof['path']) == proof['sha256']
        d = read(proof['path'])
        assert d['weights'] == row['weights'] and d['population'] == 'TUNE' and d['scenes'] == 17475
        data = np.load(d['scores']['path'])
        assert np.array_equal(data['indices'],np.asarray(meta['indices']['TUNE']))
        scores = data['scores']
        assert scores.shape == (17475,5) and np.isfinite(scores).all()
        assert abs(float(scores.mean())-row['ePDMS']) < 1e-9
    qualification = final['budget_qualification']
    assert sha(qualification['path']) == qualification['sha256']
    q = read(qualification['path'])
    assert not q['read_TUNE_scores'] and not q['read_TEST_scores']
    assert q['budget_GPU_hours'] == read(ROOT/'manifests/G1_REFERENCE_V1.json')['budget_GPU_hours']
    assert [r['update'] for r in q['points']] == [r['update'] for r in curve[:len(q['points'])]]
    assert len(q['points']) <= len(curve)
    costs = [r['cumulative_construction_GPU_hours'] for r in q['points']]
    assert all(a <= b+1e-8 for a,b in zip(costs,costs[1:]))
    first = next((i for i,c in enumerate(costs) if c > q['budget_GPU_hours']),None)
    assert q['first_over_update'] == (q['points'][first]['update'] if first is not None else None)
    eligible = []
    for index,(point,row) in enumerate(zip(q['points'],curve)):
        assert point['eligible'] == (first is None or index <= first)
        assert point['weights'] == row['weights']
        if point['eligible']:
            eligible.append(dict(row,cumulative_construction_GPU_hours=point['cumulative_construction_GPU_hours']))
    baseline = read(ROOT/'manifests/COMMON_IL_BASE_REFERENCE_V1.json')['scores']['TUNE']
    for role,rows,e0 in [('budget_selected',eligible,True),('budget_best_updated',eligible,False),
                         ('sufficient_selected',curve,True),('sufficient_best_updated',curve,False)]:
        chosen = expected_choice(rows,baseline,e0)
        observed = final[role]
        assert chosen['update'] == observed['update'] and chosen['weights'] == observed.get('weights')
        assert chosen['ePDMS'] == observed['ePDMS']
        if chosen.get('weights'):
            assert sha(chosen['weights']['path']) == chosen['weights']['sha256']
    sufficiency = read(final['sufficiency']['path'])
    assert sufficiency['decision']['action']['type'] == 'STOP_AFTER_ALL_REQUIRED_FULL_TUNE'
    save(out,dict(status='PASS_B22_FROZEN_FULL_TUNE_MATRIX_AND_BUDGET_ARGMAX_INDEPENDENT',
        time=stamp(), group=group, selection=ref(source), full_TUNE_points=len(curve),
        all_full_TUNE_matrices_recomputed=True, all_prescribed_updates_present=True,
        first_actual_over_budget_update=q['first_over_update'], no_later_point_budget_eligible=True,
        budget_and_sufficient_choices_with_and_without_E0_recomputed=True,
        selected_weight_file_SHA_verified=True, sufficiency=final['sufficiency'],
        no_updated_policy_TEST_read=True, no_training_or_selection_changes=True,
        training_and_complete_cost_audits_are_separate=True))
    print('FROZEN_TUNE_BUDGET_SELECTION_INDEPENDENT_PASS',group,len(curve),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--group',required=True,choices=GROUPS)
    audit(parser.parse_args().group)
