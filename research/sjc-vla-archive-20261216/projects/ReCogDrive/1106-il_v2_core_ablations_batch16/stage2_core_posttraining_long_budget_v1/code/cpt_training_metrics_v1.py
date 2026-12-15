"""Metadata-only training metrics; preserve allocation and kernel distinctions."""
from cpt_common_v1 import *
import argparse


def main(exp):
    costs = read(ROOT / 'analysis' / exp / 'COSTS_V1.json')
    selection = read(ROOT / 'analysis' / exp / 'SELECTED_V1.json')
    early = read(ROOT / 'acceptance' / (exp + '_EARLY_FORMAL_CONTENT_V1.json'))
    init = read(early['initialization']['path'])
    params = init['manifest']['trainable_parameters']
    assert params == sum(p['parameters'] for p in init['manifest']['trainable'])
    final_update = selection['finished_budget_epochs'] * 1341
    updates = sorted({r['target_update'] for r in costs['per_task']
        if r['training'] and r['scope'] == 'formal' and r['status'] == 'COMPLETE'})
    assert updates[-1] == final_update
    kernel_wall = 0.
    prefix_kernel_wall = 0.
    previous = 0
    missing_time_updates = 0
    for update in updates:
        endpoint = read(ROOT / 'runs' / exp / 'formal' / f'U{update:08d}_COMPLETE.json')
        assert endpoint['world'] == 16 and not endpoint['engineering_only']
        # A recovered segment can omit its prior attempt's prefix from the
        # successful rank receipt; allocation still includes the failed attempt.
        assert previous <= endpoint['initial_updates'] < update
        missing_time_updates += endpoint['initial_updates'] - previous
        seconds = max(r['training_seconds'] for r in endpoint['rank_statistics'])
        kernel_wall += seconds
        if update <= selection['chosen']['update']:
            prefix_kernel_wall += seconds
        previous = update
    assert kernel_wall > 0 and prefix_kernel_wall > 0
    value = dict(status='PASS_CPT_DECLARED_TRAINING_METRICS_FROM_IMMUTABLE_RECEIPTS',
        time=stamp(), experiment=exp, seed=SEED, device=costs['devices'], GPUs=16,
        trainable_parameters=params,
        total_resident_parameters=None,
        total_parameters_limitation='Not measured in frozen production scripts; reference policy and actor are separate for GRPO.',
        source_pool_scenes=85813, unique_observed_scenes=costs['unique_scenes_in_successful_attempts'],
        completed_epochs=selection['finished_budget_epochs'], optimizer_updates=final_update,
        executed_scene_exposures=costs['effective_scenes_whole'],
        allocated_GPU_hours=costs['whole_training_course']['GPU_hours'],
        training_task_wall_seconds_sum=costs['actual_training_task_wall_seconds_sum'],
        kernel_and_checkpoint_wall_seconds_sum=kernel_wall,
        throughput_scenes_per_second=costs['effective_scenes_whole']/kernel_wall if not missing_time_updates else None,
        mean_update_seconds=kernel_wall/final_update if not missing_time_updates else None,
        rank_time_is_partial_lower_bound=bool(missing_time_updates),
        updates_missing_rank_time=missing_time_updates,
        peak_GPU_allocated_GiB=costs['torch_peak_allocated_GiB'],
        selected_prefix=dict(updates=selection['chosen']['update'],
            nominal_epochs=selection['chosen']['epoch'],
            scene_exposures=costs['effective_scenes_selected'],
            allocated_GPU_hours=costs['selected_training_prefix']['GPU_hours'],
            kernel_and_checkpoint_wall_seconds_sum=prefix_kernel_wall),
        actual_process_CPU_seconds=None,
        CPU_reservation_hours=costs['whole_training_course']['reserved_CPU_hours'],
        training_FLOPs=None,
        FLOPs_limitation='No validated same-graph short FLOPs probe for these long courses; not replaced by parameter-count heuristics.',
        data_loading_and_checkpoint_included_in_rank_wall=True,
        initialization_excluded_from_rank_wall_but_included_in_task_allocation=True,
        parallel_rank_wall_uses_max_not_sum=True,
        parallel_tasks_not_summed_as_whole_campaign_elapsed=True,
        selection=ref(ROOT / 'analysis' / exp / 'SELECTED_V1.json'),
        allocation_costs=ref(ROOT / 'analysis' / exp / 'COSTS_V1.json'),
        original_initialization=early['initialization'],
        no_training_or_feedback_or_selection_changes=True)
    save(ROOT / 'analysis' / exp / 'TRAINING_METRICS_V1.json', value)
    print('CPT_TRAINING_METRICS_PASS', exp, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--experiment', required=True)
    main(p.parse_args().experiment)
