"""Audit every saved optimization endpoint; freeze GT-only endpoint/admission selection."""
from pathlib import Path
import concurrent.futures
import json
import sys
import numpy as np
from s201_actual_matching_v1 import read, ref, save

ROOT = Path(__file__).resolve().parents[1]
B16 = ROOT.parent
B13 = B16.parent / '1102-repair_framework_consolidation_batch13'


def one(case):
    token = case['token']
    folders = [B13 / 'stage4_v2/pairs/cases' / token,
               B13 / 'stage4_v2/pair_strengthening/A64_WARM/cases' / token]
    candidates = []
    sources = []
    baseline_error = None
    for stage, folder in enumerate(folders):
        if not (folder / 'COMPLETE.json').exists():
            assert stage == 1
            continue
        done = read(folder / 'COMPLETE.json')
        assert done['token'] == token and done['global_index'] == case['global_index']
        for cap_index, cap_entry in enumerate(done['caps']):
            assert ref(cap_entry['path']) == cap_entry
            cap = read(cap_entry['path'])
            archive = np.load(cap['artifact']['path'])
            parameters = archive['parameters'].copy()
            trajectories = archive['trajectories'].copy()
            GT = archive['GT'].copy()
            base = archive['base_mean'].copy()
            loss = np.asarray(cap['surrogate_losses'], np.float64)
            assert parameters.shape == (len(loss), 384)
            assert trajectories.shape == (len(loss), 8, 3)
            assert np.isfinite(parameters).all() and np.isfinite(trajectories).all()
            xy = (trajectories[..., :2] / np.array([40., 10.], np.float32)
                  - GT[None, :, :2] / np.array([40., 10.], np.float32))
            absolute = abs(xy)
            surrogate = np.where(absolute < 1, .5 * xy ** 2, absolute - .5).mean((1, 2))
            surrogate += .1 * (1 - np.cos(trajectories[..., 2] - GT[None, :, 2])).mean(1)
            assert np.max(abs(surrogate - loss)) < 1e-6
            if stage == 0 and cap_index == 0:
                baseline_error = float(loss[0])
            sources.append(cap_entry)
            for point in range(len(loss)):
                score = cap['scores'][point]
                assert score['arm'].startswith('iteration') and score['noise'] == 0
                candidates.append(dict(
                    stage=stage, cap_index=cap_index, point=point,
                    cap=cap['cap'], updates=cap['steps'], GT_error=float(loss[point]),
                    request=parameters[point], base_mean=base,
                    trajectory=trajectories[point], source=cap_entry,
                    actual_own=float(score['conditional_ePDMS']),
                    actual_marginal=float(score['population_marginal_scaled']),
                    actual_selection=float(score['selection_objective']),
                ))
    assert baseline_error is not None and len(candidates) >= 21
    # Only GT fit error and predeclared deterministic endpoint order enter this choice.
    gt = min(candidates, key=lambda row: (row['GT_error'], row['stage'], row['cap_index'], row['point']))
    real = max(candidates, key=lambda row: (row['actual_selection'], -row['stage'], -row['cap_index'], -row['point']))
    return dict(case=case, GT=gt, real=real, baseline_GT_error=baseline_error,
                pool_endpoints=len(candidates), optimization_sources=sources)


def public_row(row, endpoint):
    chosen = row[endpoint]
    return dict(token=row['case']['token'], global_index=row['case']['global_index'],
                session=row['case']['session'], GT_error=chosen['GT_error'],
                baseline_GT_error=row['baseline_GT_error'], stage=chosen['stage'],
                cap=chosen['cap'], point=chosen['point'], source=chosen['source'],
                actual_own_diagnostic_only=chosen['actual_own'],
                actual_marginal_diagnostic_only=chosen['actual_marginal'])


def main():
    baseline = read(B16 / 'resources/NEW_BASELINE.json')
    existing = read(baseline['pairs']['path'])
    cases = read(B13 / 'stage4_v2/pairs/CASES.json')['cases']
    assert len(cases) == 3926 and all(row['population'] == 'TRAIN' for row in cases)
    folder = ROOT / 'analysis/S204_endpoint_selection'
    folder.mkdir(parents=True, exist_ok=False)
    policy = dict(
        status='FROZEN_B16_S204_GT_ONLY_SELECTION_RULE', target_pair_count=2386,
        metric='Original SmoothL1(xy/[40,10]) mean + 0.1 mean(1-cos(yaw_error)), copied from saved float32 optimization losses.',
        endpoint_selection='Minimum GT fit error over every saved initial and actually attempted A64 endpoint; ties stage/cap-index/point.',
        admission='GT improvement > 1e-12 over native S0; then lowest endpoint GT error, tie global_index; choose2386.',
        no_actual_driving_quality_in_GT_endpoint_or_admission=True,
        pool_bias='Initial failure and A64 allocation were triggered by actual ePDMS; only final endpoint and admission quality rules are replaced.',
        no_new_optimization_or_different_optimization_budget=True,
    )
    save(folder / 'SELECTION_RULE.json', policy)
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        results = list(pool.map(one, cases))
    real = [row for row in results if row['real']['actual_own'] > 90 and row['real']['actual_marginal'] > 0]
    assert {row['case']['token'] for row in real} == {row['token'] for row in existing['rows']}
    assert len(real) == 2386
    eligible = [row for row in results if row['baseline_GT_error'] - row['GT']['GT_error'] > 1e-12]
    assert len(eligible) >= 2386, ('Insufficient predeclared GT-improving cases; do not change selection silently.', len(eligible))
    selected = sorted(eligible, key=lambda row: (row['GT']['GT_error'], row['case']['global_index']))[:2386]
    # Countercheck that replacing true quality labels does not enter GT ordering.
    ordering = [(row['GT']['GT_error'], row['case']['global_index']) for row in eligible]
    assert [item[1] for item in sorted(ordering)[:2386]] == [row['case']['global_index'] for row in selected]
    artifact = folder / 'SELECTED_GT_REQUESTS.npz'
    np.savez(artifact, indices=np.asarray([row['case']['global_index'] for row in selected]),
             requests=np.asarray([row['GT']['request'] for row in selected]),
             cap=np.asarray([row['GT']['cap'] for row in selected]),
             base_mean=np.asarray([row['GT']['base_mean'] for row in selected]),
             S0_trajectories=np.asarray([row['GT']['trajectory'] for row in selected]),
             GT_error=np.asarray([row['GT']['GT_error'] for row in selected]),
             baseline_GT_error=np.asarray([row['baseline_GT_error'] for row in selected]))
    real_tokens = {row['case']['token'] for row in real}
    save(folder / 'COMPLETE.json', dict(
        status='COMPLETE_B16_S204_SHARED_ENDPOINT_POOL_AND_GT_SELECTION',
        source_initial_manifest=ref(B13 / 'stage4_v2/pairs/CASES.json'),
        source_existing_pairs=baseline['pairs'], selection_rule=ref(folder / 'SELECTION_RULE.json'),
        original_cases=len(cases), saved_endpoints=sum(row['pool_endpoints'] for row in results),
        every_saved_candidate_not_only_real_quality_winners=True,
        original_real_selection_recovers_same_2386_tokens=True,
        eligible_GT_improving_cases=len(eligible), selected_pairs=len(selected),
        selected_GT_requests=ref(artifact), selected_rows=[public_row(row, 'GT') for row in selected],
        GT_and_real_pair_token_overlap=sum(row['case']['token'] in real_tokens for row in selected),
        all_case_GT_winners=[public_row(row, 'GT') for row in results],
        all_case_real_winners=[public_row(row, 'real') for row in results],
        optimization_sources=[source for row in results for source in row['optimization_sources']],
        effective_interface_means_still_require_native_edit_replay=True,
        no_driving_quality_prefilter_in_GT_selection=True,
        real_feedback_remains_required_for_later_A_F_and_evaluation=True,
    ))
    print('S204_SHARED_POOL_AND_GT_SELECTION_READY', len(selected), flush=True)


if __name__ == '__main__':
    main()
