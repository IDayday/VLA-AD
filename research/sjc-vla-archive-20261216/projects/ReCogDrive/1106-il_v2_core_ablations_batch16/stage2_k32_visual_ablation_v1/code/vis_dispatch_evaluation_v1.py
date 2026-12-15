"""Append all five full TUNE checkpoints, freeze, and final TRAIN/TEST jobs."""
from vis_common_v1 import *
from vis_dispatch_prepare_and_train_v2 import submit


def main():
    first = read(ROOT / 'resources/PREPARATION_AND_F_TASKS_V2.json')
    code = [ROOT / 'code' / name for name in ['vis_common_v1.py', 'vis_model_v1.py', 'vis_data_v2.py', 'vis_evaluate_v1.py']]
    code += [ROOT / 'manifests/SOURCES_V1.json']
    rows = []
    for item in first['models']:
        mode = item['mode']; key = 'no_dino' if mode == 'NO_DINO' else 'reuse_rcd'
        fixture = ROOT / 'engineering/DSW_choices_v1' / (mode + '.json')
        assert read(fixture)['status'] == 'PASS_VISUAL_F_DSW_ORDINARY_CHOICE_FIXTURE'
        prefix = 'b16_vis_k32_' + key
        gate = submit(prefix + '_choice_actual16_v1', 16, 64, 192, [], code,
            [ROOT / 'code/vis_evaluate_v1.py', 'launch', '--mode', mode, '--scope', 'REAL16_CHOICES_V1',
             '--weight-scope', 'DSW_TWO_UPDATES_V2', '--limit', 2048, '--epochs', '0,1'],
            [(fixture, 'PASS_VISUAL_F_DSW_ORDINARY_CHOICE_FIXTURE')])
        accepted = submit(prefix + '_choice_actual16_accept_v1', 0, 8, 48, [gate], [ROOT / 'code/vis_common_v1.py'],
            [ROOT / 'code/vis_accept_choices16_v1.py', '--mode', mode])
        tune = submit(prefix + '_full_TUNE_all_five_F_v1', 16, 64, 192, [item['full_F'], accepted], code,
            [ROOT / 'code/vis_evaluate_v1.py', 'launch', '--mode', mode, '--population', 'TUNE'])
        metrics = submit(prefix + '_full_TUNE_official_EC_v1', 0, 16, 96, [tune], code,
            [ROOT / 'code/vis_evaluate_v1.py', 'merge', '--mode', mode, '--population', 'TUNE'])
        frozen = submit(prefix + '_F_freeze_v1', 0, 4, 16, [metrics], code,
            [ROOT / 'code/vis_evaluate_v1.py', 'freeze', '--mode', mode])
        final = []
        for population in ['TRAIN', 'TEST']:
            prediction = submit(prefix + '_final_' + population.lower() + '_choices_v1', 16, 64, 192, [frozen], code,
                [ROOT / 'code/vis_evaluate_v1.py', 'launch', '--mode', mode, '--population', population, '--frozen'],
                [(ROOT / mode / 'workflow_v1/F_FROZEN.json', 'PASS_VISUAL_F_FROZEN_BY_FULL_TUNE')])
            final.append(submit(prefix + '_final_' + population.lower() + '_official_EC_v1', 0, 16, 96, [prediction], code,
                [ROOT / 'code/vis_evaluate_v1.py', 'merge', '--mode', mode, '--population', population, '--frozen']))
        rows.append(dict(mode=mode, choice_gate=gate, choice_gate_accept=accepted, full_TUNE=tune,
            full_TUNE_metrics=metrics, frozen=frozen, final_population_metrics=final))
    save(ROOT / 'resources/FULL_EVALUATION_DAG_V1.json', dict(status='SUBMITTED_FIVE_FULL_TUNE_AND_FINAL_TRAIN_TEST_VISUAL_EVALUATIONS',
        time=stamp(), models=rows, GPU_priority=40, CPU_priority=39,
        all_full_TUNE_epochs_required=True, no_TEST_epoch_or_architecture_selection=True,
        independent_science_cost_raw_latency_and_report_acceptance_still_required=True))
    print('VISUAL_FULL_EVALUATION_DAG_SUBMITTED', flush=True)


if __name__ == '__main__':
    main()
