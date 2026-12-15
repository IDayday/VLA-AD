"""Selected A3/F allocation prefixes versus full courses; no synthetic CPU/kernel times."""
from b19_common import *
import argparse
import math
from b19_science_closure_v2 import canonical_task, validated_aliases

POOL = Path('/mnt/workspace/compute-pool/pools/main')


def one(branch, aliases):
    root = branch_root(branch)
    accepted = root / 'acceptance/FULL_RESULTS_V1.json'
    data = read(accepted)
    assert data['status'] == 'PASS_B19_FULL_OWN_BASE_WORKFLOW_ACCEPTANCE'
    output = root / 'acceptance/SELECTED_REPAIR_TRAINING_PREFIX_COST_V1.json'
    if output.exists():
        assert read(output)['accepted_model'] == ref(accepted)
        return
    config_path = data['config']['path']
    assert ref(config_path) == data['config']
    config = read(config_path)
    workflow = Path(config['workflow_root'])
    rows = []
    for part, folder, epoch, batch, exposure in [
        ('A3', 'runs', 4, 32, 32768),
        ('F', 'scorers', int(data['TUNE_selected_epoch']), 64, 85813),
    ]:
        original = 'b19_s2_' + branch.lower() + '_' + ('A3_formal_S20261027_v1' if part == 'A3' else 'F_formal_S20261027_v1')
        ident = canonical_task(original, aliases)
        start_path = POOL / 'claims' / ident / 'STARTED.json'
        end_path = POOL / 'results' / (ident + '.json')
        spec_path = POOL / 'tasks' / (ident + '.json')
        start, end, spec = read(start_path), read(end_path), read(spec_path)
        assert end['status'] == 'COMPLETE' and spec['resources']['gpus'] == 16
        run = workflow / folder / config['name'] / 'formal'
        checkpoint = run / f'epoch{epoch}' / ('evaluation/TUNE/COMPLETE.json' if part == 'F' and epoch == 0 else 'COMPLETE.json')
        selected = read(checkpoint)
        begin_time = datetime.datetime.fromisoformat(start['time'])
        prefix_seconds = (datetime.datetime.fromisoformat(selected['time']) - begin_time).total_seconds()
        course_seconds = (datetime.datetime.fromisoformat(end['time']) - begin_time).total_seconds()
        assert 0 < prefix_seconds <= course_seconds + 1
        selected_exposure, full_exposure = 0, 0
        for e in range(1, 5):
            proof = read(run / f'epoch{e}/COMPLETE.json')
            assert proof['exposed'] == exposure
            full_exposure += proof['exposed']
            if e <= epoch:
                selected_exposure += proof['exposed']
        resources = spec['resources']
        rows.append(dict(module=part, original_task=original, actual_task=ident,
            used_resource_retry_alias=original != ident, node=end.get('node', start['owner']['node']),
            selected_epoch=epoch, full_course_epochs=4, selected_prefix_wall_seconds=prefix_seconds,
            completed_task_wall_seconds=course_seconds, allocated_GPUs=resources['gpus'],
            selected_prefix_allocated_GPU_hours=resources['gpus'] * prefix_seconds / 3600,
            complete_task_allocated_GPU_hours=resources['gpus'] * course_seconds / 3600,
            selected_prefix_reserved_CPU_hours=resources['cpus'] * prefix_seconds / 3600,
            complete_task_reserved_CPU_hours=resources['cpus'] * course_seconds / 3600,
            selected_weight_valid_scene_exposures=selected_exposure, full_course_valid_scene_exposures=full_exposure,
            selected_weight_updates=epoch * math.ceil(exposure / batch), full_course_updates=4 * math.ceil(exposure / batch),
            actual_process_CPU_seconds_for_prefix_not_separately_recorded=True,
            allocation_prefix_includes_initialization_and_preceding_inline_evaluation=True,
            not_update_only_time_and_not_a_claim_that_selection_stopped_at_this_epoch=True,
            checkpoint=ref(checkpoint), specification=ref(spec_path), start=ref(start_path), end=ref(end_path)))
    save(output, dict(status='PASS_SELECTED_REPAIR_TRAINING_PREFIX_AND_FULL_COURSE_ALLOCATION_COSTS',
        time=stamp(), branch=branch, accepted_model=ref(accepted), rows=rows,
        selected_prefix_allocated_GPU_hours=sum(row['selected_prefix_allocated_GPU_hours'] for row in rows),
        completed_A3_F_tasks_allocated_GPU_hours=sum(row['complete_task_allocated_GPU_hours'] for row in rows),
        only_selected_complete_attempts_here_interrupted_attempt_costs_must_also_enter_overall_ledger=True,
        reserved_CPU_hours_are_not_measured_process_CPU_seconds=True,
        source_Base_posttraining_and_feedback_GT_cache_evaluation_not_in_these_two_training_rows=True))
    print('B19_SELECTED_REPAIR_PREFIX_COSTS_PASS ' + json.dumps(dict(branch=branch,
        prefix_GPUh=sum(row['selected_prefix_allocated_GPU_hours'] for row in rows),
        complete_GPUh=sum(row['complete_task_allocated_GPU_hours'] for row in rows), evidence=str(output))), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--branch', choices=BRANCHES)
    args = parser.parse_args()
    tasks = {path.stem: read(path) for path in (POOL / 'tasks').glob('b19_s2_*.json')}
    tasks = {key: value for key, value in tasks.items() if value['group'] == 'b19_stage2_v1'}
    aliases = validated_aliases(tasks)
    for branch in [args.branch] if args.branch else BRANCHES:
        if (branch_root(branch) / 'acceptance/FULL_RESULTS_V1.json').exists():
            one(branch, aliases)
