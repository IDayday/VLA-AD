"""Summarize every predeclared S216 seed against its same-seed real-only recipe.

Session intervals condition on these fixed trained models.  They are separate
from the three observed training-seed differences and do not prove equivalence.
"""
from s215_common_v1 import *
import numpy as np


def main():
    extra = ROOT / 'S216_targeted_build'
    assert read(extra / 'REPEAT_DECISION_V1.json')['status'] == 'OPEN_S216_TWO_DECLARED_TRAINING_REPEATS'
    evidence = W / '1106-il_v2_k32_cross_benchmark_evaluation/resources/WORKFLOW_ACCEPTANCE_V3.json'
    old = next(g for g in read(evidence)['groups'] if g['K'] == 32 and g['dose'] == 1.)
    assert len(old['models']) == 3
    by_seed = {m['seed']: m for m in old['models']}
    current = {}
    for seed in [20261026, 20261027, 20261028]:
        path = extra / ('ACCEPTANCE_V1.json' if seed == 20261027 else f'REPEATS/S{seed}/ACCEPTANCE_V1.json')
        item = read(path)
        assert item['status'].startswith('PASS')
        current[seed] = (path, item)
    metadata = read(NV / 'resources/DATA.json')
    output = []
    seed_values = []
    for population in ['TRAIN', 'TUNE', 'TEST']:
        differences, original_scores, new_scores, refs = [], [], [], []
        canonical_indices = None
        for seed in sorted(current):
            path, record = current[seed]
            new = record['population_metrics'][population]
            base = next(row for row in by_seed[seed]['rows'] if row['main'] and row['population'] == population)
            assert ref(base['source']['path']) == base['source']
            new_result, base_result = read(new['source']['path']), read(base['source']['path'])
            with np.load(new_result['result']['path']) as a, np.load(base_result['result']['path']) as b:
                assert np.array_equal(a['indices'], b['indices'])
                indices = a['indices'].copy()
                assert canonical_indices is None or np.array_equal(indices, canonical_indices)
                canonical_indices = indices
                na = a['selected_per_noise'].mean(1)
                nb = b['selected_per_noise'].mean(1)
                assert abs(float(na.mean()) - new['ePDMS']) < 1e-9
                assert abs(float(nb.mean()) - base['ePDMS']) < 1e-9
                differences.append(na - nb)
            original_scores.append(base['ePDMS'])
            new_scores.append(new['ePDMS'])
            seed_values.append(dict(population=population, seed=seed, real_only=base['ePDMS'],
                                    mixed_library=new['ePDMS'], delta=new['ePDMS'] - base['ePDMS'],
                                    mixed_epoch=new['epoch'], real_epoch=base['epoch']))
            refs.append(dict(seed=seed, mixed_acceptance=ref(path), new=ref(new['source']['path']), old=base['source']))
        sessions = np.array([metadata['rows'][int(i)]['session'] for i in canonical_indices])
        unique = np.unique(sessions)
        draw = np.random.default_rng(20261116).integers(0, len(unique), (5000, len(unique)))
        counts = np.array([(sessions == log).sum() for log in unique])
        def interval(diff):
            sums = np.array([diff[sessions == log].sum() for log in unique])
            boot = sums[draw].sum(1) / counts[draw].sum(1)
            return np.quantile(boot, [.025, .975]).tolist()
        difference = np.mean(differences, axis=0)
        output.append(dict(population=population, scenes=len(canonical_indices), sessions=len(unique),
                           seeds=sorted(current), real_only_mean=float(np.mean(original_scores)),
                           real_only_sample_std=float(np.std(original_scores, ddof=1)),
                           mixed_library_mean=float(np.mean(new_scores)),
                           mixed_library_sample_std=float(np.std(new_scores, ddof=1)),
                           mean_paired_delta=float(difference.mean()),
                           fixed_three_models_session95=interval(difference),
                           per_seed_session95=[dict(seed=seed, interval=interval(diff))
                                               for seed, diff in zip(sorted(current), differences)],
                           source=refs))
    save(extra / 'THREE_SEED_COMPARISON_V1.json', dict(
        status='PASS_S216_ALL_THREE_SEEDS_MATCHED_REAL_ONLY_COMPARISON',
        time=datetime.datetime.now(datetime.timezone.utc).isoformat(), rows=output,
        per_seed=seed_values, baseline_three_seed_evidence=ref(evidence),
        repeat_decision=ref(extra / 'REPEAT_DECISION_V1.json'),
        all_declared_seeds_retained=True, means_are_individual_policy_scores_not_an_ensemble=True,
        session_intervals_do_not_include_training_seed_uncertainty=True,
        no_new_main_or_new_test_selection=True))
    print('S216_ALL_THREE_SEEDS_AND_MATCHED_BASELINES_SUMMARIZED', flush=True)


if __name__ == '__main__':
    main()
