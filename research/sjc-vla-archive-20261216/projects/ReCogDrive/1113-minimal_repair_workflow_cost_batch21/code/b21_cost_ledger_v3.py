"""Read-only task/evidence accounting; drafts do not certify a finished workflow."""
from b21_common_v1 import *
import argparse, collections


def option(argv, flag, default=None):
    return argv[argv.index(flag) + 1] if flag in argv else default


def category(task):
    argv = task['argv']
    scripts = [Path(x).name for x in argv if x.endswith('.py')]
    script = next((s for s in reversed(scripts) if s != 'b21_no_fill_cpu_job_v1.py'), '')
    ident = task['id']
    group = 'G1_FULL_REFERENCE' if '_g1_' in ident else 'G2_INITIAL_ONLY' if '_g2_' in ident else 'SHARED'
    scope = option(argv, '--scope', 'formal')
    if script in ['b21_prefix_pool_v3.py', 'b21_prefix_pool_v4.py']:
        return 'P0_raw_prefix', 'construction', 'SHARED'
    if script == 'b21_scene_merge_v1.py':
        return 'P0_scene_pack', 'construction', 'SHARED'
    if script == 'b21_Base_bounded_v4.py':
        return 'P0_Base_scoring_valid_recovery', 'construction', 'SHARED'
    if script == 'b21_Base_aggregate_v2.py':
        return 'P0_Base_aggregate', 'construction', 'SHARED'
    if script == 'b21_pair_pool_v3.py':
        action = next(x for x in argv if x in ['initial_pool', 'merge_initial', 'warm_pool', 'merge_warm'])
        return ('P1_' + action, 'engineering_recovery' if action == 'merge_warm' else 'construction',
                'G1_FULL_REFERENCE' if 'warm' in action else 'SHARED')
    if script == 'b21_G1_ordered_collect_v4.py':
        return 'P1_pair_collect', 'construction', 'G1_FULL_REFERENCE'
    if script == 'b21_fit_bank_v1.py':
        return 'P2_fixed_library', 'construction', option(argv, '--group')
    if script == 'b21_feedback_pool_v3.py' and scope == 'formal':
        return 'P3_own_TRAIN_feedback', 'construction', group
    if script == 'b21_feedback_merge_v2.py':
        return 'P3_TRAIN_labels_teacher_pack', 'construction', group
    if script == 'b21_A_job_v3.py' and scope == 'formal':
        return 'P4_A_full_training', 'construction', group
    if script in ['b21_prediction_dispatch_v1.py', 'b21_prediction_v1.py']:
        pop = option(argv, '--population', 'TRAIN_TUNE')
        return ('P5_A_' + pop, 'final_evaluation' if pop == 'TEST' else 'construction', group)
    if script == 'b21_F_job_v2.py' and scope == 'formal':
        return 'P6_F_full_training', 'construction', group
    if script in ['b21_F_choices_v1.py', 'b21_F_choices_v2.py']:
        pop = option(argv, '--population', 'TUNE')
        return ('P6_F_choices_' + pop, 'construction' if pop == 'TUNE' else 'final_evaluation', group)
    if script in ['b21_selected_G_policy_v2.py', 'b21_selected_policy_aggregate_v1.py']:
        pop = option(argv, '--population', 'TUNE')
        phase = 'selected_G5' if script == 'b21_selected_G_policy_v2.py' else 'official_aggregate'
        return ('P6_' + phase + '_' + pop, 'construction' if pop == 'TUNE' else 'final_evaluation', group)
    if script == 'b21_F_freeze_v1.py':
        return 'P6_F_freeze', 'construction', group
    if script == 'b21_final_raw_prefix_v1.py':
        return 'P7_final_TEST_raw_input', 'final_evaluation', 'SHARED'
    if script in ['b21_model_acceptance_v1.py', 'b21_cost_ledger_v1.py', 'b21_cost_ledger_v2.py', 'b21_cost_ledger_v3.py']:
        return 'independent_acceptance_and_reporting', 'audit', group
    if script == 'b21_base_score_v2.py':
        return 'P0_Base_failed_attempt', 'engineering_recovery', 'SHARED'
    return script or ident, 'engineering', group


def tasks():
    rows = []
    for path in sorted((POOL / 'tasks').glob('b21_*.json')):
        task = read(path)
        ident = task['id']
        startpath = POOL / 'claims' / ident / 'STARTED.json'
        if not startpath.exists():
            continue
        start = read(startpath)
        endpath = POOL / 'results' / (ident + '.json')
        end = read(endpath) if endpath.exists() else None
        phase, kind, group = category(task)
        if kind == 'construction' and end and end['status'] != 'COMPLETE':
            kind = 'engineering_recovery'
        seconds = None if end is None else (datetime.datetime.fromisoformat(end['time']) - datetime.datetime.fromisoformat(start['time'])).total_seconds()
        assert seconds is None or seconds >= 0
        allocation = start['allocation']
        node = start['owner']['node']
        fencepath = ROOT / 'resources/no_fill_measurements_v1' / node / (ident + '_COST.json')
        fence = read(fencepath) if fencepath.exists() else None
        measured = fence['measured_child_wall_seconds'] if fence else seconds
        gpus = len(allocation['devices'])
        cpus = len(allocation['cpu_ids'])
        rows.append(dict(task=ident, stage=phase, classification=kind, group=group,
            state=end['status'] if end else 'RUNNING_NOT_FINAL', task_definition=ref(path),
            started=start['time'], ended=end['time'] if end else None,
            allocated_wall_seconds=seconds, measured_child_wall_seconds=measured,
            fill_wait_seconds=fence['fill_quiescence_wait_seconds'] if fence else None,
            allocated_GPU_count=gpus, allocated_GPU_hours=None if seconds is None else gpus * seconds / 3600,
            CPU_reserved_hours=None if seconds is None else cpus * seconds / 3600,
            actual_process_CPU_seconds=None,
            actual_process_CPU_note='Collected from stage scientific receipts below; reservation is not CPU consumption',
            node=node, after=task.get('after', []), no_utilization_discount=True,
            source_start=ref(startpath), source_result=ref(endpath) if end else None))
    return rows


def interval_union(intervals):
    values = sorted((datetime.datetime.fromisoformat(a).timestamp(), datetime.datetime.fromisoformat(b).timestamp())
                    for a, b in intervals if b is not None)
    total = 0.; end = None
    for a, b in values:
        total += b - max(a, end if end is not None else a) if end is None or b > end else 0.
        end = max(end if end is not None else b, b)
    return total


def group_total(rows, group, kind):
    selected = [r for r in rows if r['group'] in [group, 'SHARED'] and r['classification'] == kind]
    complete = [r for r in selected if r['state'] == 'COMPLETE']
    start = min((r['started'] for r in complete), default=None)
    end = max((r['ended'] for r in complete), default=None)
    return dict(completed_tasks=len(complete), task_ids=[r['task'] for r in complete],
        allocated_GPU_hours=sum(r['allocated_GPU_hours'] for r in complete),
        CPU_reserved_hours=sum(r['CPU_reserved_hours'] for r in complete),
        summed_measured_task_wall_seconds=sum(r['measured_child_wall_seconds'] for r in complete),
        measured_task_interval_union_seconds=interval_union([(r['started'], r['ended']) for r in complete]),
        actual_replay_schedule_elapsed_seconds=(datetime.datetime.fromisoformat(end) - datetime.datetime.fromisoformat(start)).total_seconds() if start else None,
        elapsed_is_this_shared_resource_schedule_not_a_fresh_single_method_latency=True,
        summed_wall_is_not_elapsed_or_a_parallel_critical_path=True,
        actual_process_CPU_seconds_not_inferred_from_reservation=True)


def paired_counts():
    initial = read(ROOT / 'manifests/GT_INITIAL_COMPLETE_V1.json')
    warm = read(ROOT / 'G1_FULL_REFERENCE/GT_warm_v1/COMPLETE.json')
    result = []
    for label, records in [('initial', initial['rows']), ('warm', warm['rows'])]:
        counts = collections.Counter()
        CPU = 0.; seconds = 0.; gpu_peak = 0; sources = []
        for row in records:
            p = row['source']['path']; value = read(p)
            counts.update(value['counts']); CPU += value['worker_CPU_seconds']
            seconds += value['optimizer_GPU_wall_seconds']; gpu_peak = max(gpu_peak, value['GPU_peak_bytes'])
            sources.append(row['source'])
        result.append(dict(stage=label, attempted=len(records), counts=dict(counts),
            recorded_worker_CPU_seconds=CPU, recorded_optimizer_GPU_worker_wall_seconds=seconds,
            maximum_worker_GPU_allocated_bytes=gpu_peak, sources=sources,
            CPU_is_lower_bound_missing_metric_process_CPU=True,
            worker_wall_sum_not_parallel_elapsed=True))
    assert result[0]['attempted'] == 3926 and result[1]['attempted'] == 1557
    assert result[0]['counts']['updates'] == 3926 * 72
    assert result[1]['counts']['updates'] == 1557 * 120
    return result


def flops(counts, output):
    review = read(ROOT / 'flops/SHORT_PROBE_COUNTS_REVIEW_V2.json')['probes']
    raw = read(ROOT / 'engineering/RAW_FLOPS_DSW_V1.json')
    raw['stages'] = review['raw']['stages']
    raw['stage_sums'] = {key: dict(registered=sum(c['registered_kernel_FLOPs'] for c in values), estimated_scalar=sum(c['estimated_scalar_FLOPs'] for c in values)) for key, values in raw['stages'].items()}
    gt = dict(phases=review['GT']['phases'])
    cache = dict(rows=[dict(counts=c) for c in review['G']['rows']])
    coverage = read(ROOT / 'engineering/LOGICAL_FLOPS_COVERAGE_AUDIT_V1.json')
    assert read(ROOT / 'engineering/P0_IMAGE_GEOMETRY_FULL_V1.json')['status'].startswith('PASS')
    rows = []
    def add(stage, group, multiplier, unit, description):
        registered = unit.get('registered_kernel_FLOPs', unit.get('registered', 0))
        scalar = unit.get('estimated_scalar_FLOPs', unit.get('estimated_scalar', 0))
        rows.append(dict(stage=stage, group=group, actual_multiplier=multiplier,
            registered_matrix_attention_FLOPs=int(registered * multiplier),
            estimated_scalar_FLOPs=int(scalar * multiplier), description=description,
            not_hardware_measured_FLOPs=True))
    for stage in ['ReCogDrive_visual_and_VLM', 'interface_projection', 'DrivoR_front_visual', 'DrivoR_frozen_ego']:
        add('P0_' + stage, 'SHARED', 103288, raw['stage_sums'][stage],
            '103288 TRAIN/TUNE images, fixed 2800 padded interface; JPEG/tile audit complete')
    add('P0_Base_G5', 'SHARED', 85813 * 5, raw['stages']['original_G5'][0],
        'P0 original uncached G5; five noises on TRAIN only, zero G on TUNE')
    for row in counts:
        group = 'SHARED' if row['stage'] == 'initial' else 'G1_FULL_REFERENCE'
        n = row['attempted']; c = row['counts']
        add('P1_' + row['stage'] + '_native_G5', group, n, raw['stages']['original_G5'][0], 'One native unedited preparation per attempted scene')
        add('P1_' + row['stage'] + '_loss_forward', group, c['forward_G5'] - n,
            gt['phases']['forward'], 'All checkpoints including step zero/end; GT edit/loss scalar arithmetic is a representative estimate')
        add('P1_' + row['stage'] + '_input_backward', group, c['backward_G5'],
            gt['phases']['backward'], 'Actual frozen-head input backward; not three times forward')
        add('P1_' + row['stage'] + '_optimizer', group, c['updates'], gt['phases']['optimizer'], '384-vector Adam and projection')
    for group in ['G1_FULL_REFERENCE', 'G2_INITIAL_ONLY']:
        completed_shards = [read(p) for p in (ROOT / group / 'feedback/v1/K32/formal/launches').glob('*/COMPLETE.json')]
        observed_calls = sum(row['original_G5_calls'] for row in completed_shards)
        add('P3_TRAIN_G5_completed_shards', group, observed_calls, cache['rows'][1]['counts'],
            'Only completed measured shards. Required final total is 85813*32*5+32768; unfinished predictions are not counted as executed')
        workflow = ROOT / group / 'workflow_v1'
        cfg = read(ROOT / 'configs' / (group + '.json'))
        prediction = workflow / 'predictions' / cfg['name'] / 'TRAIN_TUNE/COMPLETE.json'
        inference_probe = ROOT / 'engineering/A_INFERENCE_ONLY_FLOPS_V3.json'
        if prediction.exists() and inference_probe.exists():
            pred = read(prediction); probe = read(inference_probe)
            assert pred['scenes'] == 103288
            add('P5_own_A_inference', group, pred['scenes'] / probe['scenes'], probe['counts'],
                'Actual completed TRAIN/TUNE summary inference, no supervised loss or backward; algebra linear in independent scene count')
        choice = workflow / 'F_choices/TUNE/formal/COMPLETE.json'
        if choice.exists():
            chosen = read(choice)
            assert chosen['scenes'] == 17475 and len(chosen['rows']) == 5
            probe = read(ROOT / 'engineering/F_FROZEN_POSITION_AND_INFERENCE_FLOPS_V1.json')
            add('P6_joint_F_TUNE_all_epochs', group, 17475 * 5 / 4, review['F_inference']['counts'],
                'Position encoding and joint 33-candidate F for every required epoch; four-scene arithmetic probe')
        selected = workflow / 'selected_G_policy/TUNE/formal/COMPLETE.json'
        if selected.exists():
            chosen = read(selected)
            add('P6_TUNE_unique_selected_original_G5', group, chosen['cost']['original_G5_calls'], cache['rows'][1]['counts'],
                'Only actual distinct selected scene/candidate branches, five noises; no A-prefix reuse')
        metrics_path = ROOT / group / 'costs/TRAINING_METRICS_FLOPS_REVIEW_V2.json'
        if metrics_path.exists():
            value = read(metrics_path)
            for row in value['rows']:
                rows.append(dict(stage='P4_P6_' + row['stage'] + '_training', group=group,
                    registered_matrix_attention_FLOPs=row['registered_training_loop_FLOPs'] + row['frozen_neural_setup_registered_FLOPs'],
                    estimated_scalar_FLOPs=row['estimated_training_loop_scalar_FLOPs'] + row['frozen_neural_setup_estimated_scalar_FLOPs'],
                    description='Actual distributed updates plus repeated frozen setup; from independently accepted training metrics',
                    not_hardware_measured_FLOPs=True))
    result = dict(status='PARTIAL_EXECUTION_AND_FLOPS_LEDGER_AWAIT_FINAL_PHASES', time=stamp(), rows=rows,
        short_probe_coverage=ref(ROOT / 'engineering/LOGICAL_FLOPS_COVERAGE_AUDIT_V1.json'),
        explicit_not_yet_covered=['P5 own A prediction', 'P6 F choices and selected TUNE G',
            'Final TEST/ TRAIN evaluation separately', 'Deployment bundle and original-image replay'],
        CPU_geometry_SVD_clustering_IO_random_communication_excluded=True,
        GT_selected_endpoint_edit_scalar_not_in_probe=True,
        ancillary_resampling_upper_bound_per_raw_image=coverage['bicubic_auxiliary_bound']['upper_bound_FLOPs'])
    save(output / 'PER_STAGE_FLOPS.json', result)
    return result


def main(a):
    rows = tasks()
    counts = paired_counts()
    folder = ROOT / 'costs' / ('draft_' + datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    folder.mkdir(parents=True, exist_ok=False)
    (folder / 'STAGE_LEDGER.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n' for r in rows))
    save(folder / 'GT_EXECUTION_COUNTS.json', dict(status='PASS_ALL_INITIAL_AND_WARM_COUNTERS', rows=counts,
        initial_all_attempts_not_just_successes=True, warm_all_1557_attempts_not_just_17_successes=True))
    ff = flops(counts, folder)
    groups = {}
    for group in ['G1_FULL_REFERENCE', 'G2_INITIAL_ONLY']:
        groups[group] = dict(partial_cold_single_method=group_total(rows, group, 'construction'),
            final_evaluation_separate=group_total(rows, group, 'final_evaluation'),
            shared_prefix_is_counted_once_in_each_independent_cold_method=True,
            incremental_definition='With independently accepted raw prefix / Base / GT initial assets available, subtract their explicitly listed shared tasks; G1 warm is not shared',
            unknown_or_incomplete_cost_is_not_zero=True)
    valid = [r for r in rows if r['allocated_GPU_hours'] is not None]
    total = dict(status='PARTIAL_B21_COST_EVIDENCE_NOT_FINAL_DELIVERY', time=stamp(), groups=groups,
        actual_deduplicated_experiment=dict(allocated_GPU_hours=sum(r['allocated_GPU_hours'] for r in valid),
            CPU_reserved_hours=sum(r['CPU_reserved_hours'] for r in valid),
            scope='Completed public DLC task allocations only; DSW engineering is separate and is not asserted to be free',
            includes_engineering_and_failed_attempts=True, includes_running_unfinished=False,
            source_task_count=len(valid), fill_and_resource_lifecycle_outside_this_prefix_not_scientific_cost=True),
        accounting_limits=['Base valid 520 records from old failed attempt have measured CPU, but no isolated parallel wall duration',
            'GT metric child CPU was not recorded; parent CPU is a strict lower bound',
            'Existing official simulation cache and published backbone training are external prerequisites, original costs not zero or known',
            'This accounting snapshot has no fresh single-method end-to-end cold-start wall experiment',
            'Final inference, training and FLOPs phase coverage still pending',
            'Fused SDPA scalar estimates have been reviewed separately; small fused bias additions/masking are not claimed hardware-exact'],
        ledger=ref(folder / 'STAGE_LEDGER.jsonl'), GT_counts=ref(folder / 'GT_EXECUTION_COUNTS.json'),
        FLOPs=ref(folder / 'PER_STAGE_FLOPS.json'), not_final_delivery=True)
    save(folder / 'PER_GROUP_TOTALS.json', total)
    save(ROOT / 'costs/LATEST_DRAFT_V1.json', dict(status=total['status'], time=stamp(), source=ref(folder / 'PER_GROUP_TOTALS.json')), replace=True)
    print('B21_COST_EVIDENCE_SNAPSHOT', folder, total['actual_deduplicated_experiment'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    args = parser.parse_args()
    main(args)
