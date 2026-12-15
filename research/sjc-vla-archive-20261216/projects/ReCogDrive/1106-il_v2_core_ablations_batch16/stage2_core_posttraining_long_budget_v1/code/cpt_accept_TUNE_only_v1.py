"""Interim complete-curve acceptance; not a final model/report or release gate."""
from cpt_common_v1 import *
import argparse


def main(exp):
    import numpy as np
    cfg = read(ROOT / 'configs' / (exp + '.json'))
    assert cfg['kind'] == 'GRPO'
    assert read(ROOT / 'acceptance' / (exp + '_TRAINING_10E_COMPLETE_V1.json'))['status'].startswith('PASS_')
    source = ROOT / 'analysis' / exp / 'SELECTED_V1.json'; selected = read(source)
    assert selected['status'] == 'FROZEN_CPT_TUNE_SELECTED_COMPLETE_COURSE_REPRESENTATIVE'
    assert selected['finished_budget_epochs'] == 10 and selected['TEST_not_used']
    expected = [335, 670] + [1341*i for i in range(1, 11)]
    assert [r['update'] for r in selected['complete_curve']] == expected
    for row in selected['complete_curve']:
        assert row['source'] == ref(row['source']['path'])
        receipt = read(row['source']['path'])
        values = np.load(receipt['result']['path'])
        assert values.shape == (17475, 5) and np.isfinite(values).all()
        assert receipt['full_population'] and receipt['exact_actual_policy_joint_EC'] and not receipt['engineering_only']
        assert receipt['update'] == row['update']
        assert abs(values.mean()-row['ePDMS']) < 1e-10 and abs(receipt['ePDMS']-row['ePDMS']) < 1e-10
    best = max(selected['complete_curve'], key=lambda r: (r['ePDMS'], -r['update']))
    assert selected['chosen'] == best
    base_path = NV / 'il_baseline/summary/TUNE/COMPLETE.json'
    base = read(base_path)['mean5']['IL_BASE']
    save(ROOT / 'acceptance' / (exp + '_FULL_TUNE_SELECTION_V1.json'), dict(
        status='PASS_CPT_ONE_COMPLETE_GRPO_TUNE_CURVE_AND_SELECTION_ONLY', time=stamp(), experiment=exp,
        chosen=best, all_12_trained_checkpoints_scored=True, each_scenes=17475, five_noise_fixed_protocol=True,
        Base_TUNE_ePDMS=base, chosen_minus_Base_TUNE=best['ePDMS']-base, Base_source=ref(base_path),
        zero_update_original_is_a_separate_reference_not_a_posttrained_candidate=True,
        complete_training_course=ref(ROOT / 'acceptance' / (exp + '_TRAINING_10E_COMPLETE_V1.json')),
        source_selection=ref(source), TRAIN_TEST_not_read_by_this_audit=True,
        final_three_population_cost_report_acceptance_still_required=True,
        no_resource_release_or_overall_scope_completion=True))
    print('CPT_ONE_FULL_GRPO_TUNE_SELECTION_ACCEPTED', exp, best['update'], best['ePDMS'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--experiment', choices=['S249', 'S251'], required=True)
    main(p.parse_args().experiment)
