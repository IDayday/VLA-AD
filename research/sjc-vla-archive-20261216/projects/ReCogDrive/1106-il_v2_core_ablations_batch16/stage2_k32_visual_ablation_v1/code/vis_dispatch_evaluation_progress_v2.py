"""New task IDs/output scope; preserve training and all scientific choices."""
from vis_common_v1 import *
from vis_dispatch_prepare_and_train_v2 import submit


def main():
    recovery = ROOT / 'resources/evaluation_progress_recovery_v2'
    assert read(recovery / 'UNCLAIMED_ARCHIVE_COMPLETE.json')['status'].startswith('PASS_15_UNCLAIMED')
    assert read(ROOT / 'engineering/progress_dsw_v2/COMPLETE.json')['status'] == 'PASS_BOTH_DSW_UNEVEN_PROGRESS_REFERENCES'
    first = read(ROOT / 'resources/PREPARATION_AND_F_TASKS_V2.json')
    code = [ROOT / 'code' / n for n in ['vis_common_v1.py', 'vis_model_v1.py', 'vis_data_v2.py', 'vis_evaluate_v2.py']]
    models = []
    for m in first['models']:
        mode = m['mode']; prefix = 'b16_vis_k32_' + mode.lower()
        fixture = ROOT / 'engineering/progress_dsw_v2' / mode / 'COMPLETE.json'
        gate = submit(prefix + '_choice_unequal_actual16_v2', 16, 64, 192, [], code,
            [ROOT / 'code/vis_evaluate_v2.py', 'launch', '--mode', mode,
             '--scope', 'REAL16_CHOICES_PROGRESS_V2', '--weight-scope', 'DSW_TWO_UPDATES_V2',
             '--limit', 2176, '--epochs', '0,1'], [(fixture, 'PASS_DSW_2176_UNEVEN_GATE_REFERENCE')])
        accept = submit(prefix + '_choice_unequal_accept_v2', 0, 8, 48, [gate], code,
            [ROOT / 'code/vis_accept_uneven_choices16_v2.py', '--mode', mode])
        proof = ROOT / 'acceptance' / (mode + '_UNEQUAL_CHOICES_REAL16_V2.json')
        scope = ['--scope', 'formal_progress_v2']
        tune = submit(prefix + '_full_TUNE_all_F_progress_v2', 16, 64, 192, [m['full_F'], accept], code,
            [ROOT / 'code/vis_evaluate_v2.py', 'launch', '--mode', mode, '--population', 'TUNE'] + scope,
            [(proof, 'PASS_VISUAL_F_REAL16_UNEQUAL_SHARDS_AND_PARENT_PROGRESS')])
        metrics = submit(prefix + '_TUNE_actual_EC_progress_v2', 0, 16, 96, [tune], code,
            [ROOT / 'code/vis_evaluate_v2.py', 'merge', '--mode', mode, '--population', 'TUNE'] + scope)
        frozen = submit(prefix + '_freeze_progress_v2', 0, 4, 16, [metrics], code,
            [ROOT / 'code/vis_evaluate_v2.py', 'freeze', '--mode', mode])
        final = []
        for population in ['TRAIN', 'TEST']:
            choices = submit(prefix + '_final_' + population.lower() + '_choices_progress_v2', 16, 64, 192, [frozen], code,
                [ROOT / 'code/vis_evaluate_v2.py', 'launch', '--mode', mode, '--population', population, '--frozen'] + scope,
                [(Path(read(ROOT / 'configs' / (mode + '.json'))['workflow_root']) / 'F_FROZEN.json', 'PASS_VISUAL_F_FROZEN_BY_FULL_TUNE')])
            final.append(submit(prefix + '_final_' + population.lower() + '_EC_progress_v2', 0, 16, 96, [choices], code,
                [ROOT / 'code/vis_evaluate_v2.py', 'merge', '--mode', mode, '--population', population, '--frozen'] + scope))
        science = submit(prefix + '_science_accept_progress_v2', 0, 12, 96, final,
            [ROOT / 'code/vis_common_v1.py', ROOT / 'code/vis_accept_model_v1.py'],
            [ROOT / 'code/vis_accept_model_v1.py', '--mode', mode])
        models.append(dict(mode=mode, uneven_actual16=gate, uneven_accept=accept,
            full_TUNE=tune, full_TUNE_metrics=metrics, frozen=frozen, final_population_metrics=final,
            scientific_acceptance=science, original_full_F=m['full_F']))
    save(ROOT / 'resources/FULL_EVALUATION_DAG_V2.json', dict(status='SUBMITTED_PROGRESS_ONLY_RECOVERY_WITH_UNEQUAL_16_GATE',
        time=stamp(), models=models, original_training_reused=True, evaluation_output_scope='formal_progress_v2',
        original_failed_and_15_archived_definitions_retained=True, scientific_math_and_budget_unchanged=True,
        GPU_priority=40, CPU_priority=39, recovery=ref(recovery / 'CAUSE_V1.json')))
    print('VISUAL_PROGRESS_RECOVERY_20_TASKS_SUBMITTED_SAME_WEIGHTS_AND_FULL_EVALUATIONS', flush=True)


if __name__ == '__main__':
    main()
