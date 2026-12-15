"""Finalize declared-scope cost ledgers only after both full model acceptances."""
from b21_common_v1 import *
import copy, subprocess


def main():
    import numpy as np
    import b21_cost_ledger_v3 as ledger
    groups = ['G1_FULL_REFERENCE', 'G2_INITIAL_ONLY']
    for group in groups:
        proof = read(ROOT / 'acceptance' / (group + '.json'))
        assert proof['status'] == 'PASS_B21_INDEPENDENT_FULL_MODEL_AND_ELEVEN_METRICS'
        assert proof['TRAIN_TUNE_TEST_complete']
    assert read(ROOT / 'manifests/FINAL_MODELS.json')['status'] == 'PASS_B21_TWO_OWN_DEPLOYABLE_MODEL_BUNDLES'
    subprocess.run([sys.executable, '-B', str(ROOT / 'code/b21_flops_scalar_review_v1.py')], check=True)
    destination = ROOT / 'costs/final_v1'
    destination.mkdir(parents=True, exist_ok=False)
    rows = ledger.tasks()
    counts = ledger.paired_counts()
    flop_work = destination / 'flops'
    flop_work.mkdir()
    computed = ledger.flops(counts, flop_work)
    required = ['P3_TRAIN_G5_completed_shards', 'P4_P6_A_training', 'P4_P6_F_training',
        'P5_own_A_inference', 'P6_joint_F_TUNE_all_epochs', 'P6_TUNE_unique_selected_original_G5']
    totals = {}
    for group in groups:
        group_rows = [r for r in computed['rows'] if r['group'] in [group, 'SHARED']]
        own = [r for r in computed['rows'] if r['group'] == group]
        names = {r['stage'] for r in own}
        assert set(required) <= names, (group, names)
        p3 = next(r for r in own if r['stage'] == 'P3_TRAIN_G5_completed_shards')
        assert p3['actual_multiplier'] == 85813 * 32 * 5 + 32768
        candidate_tasks = [r for r in rows if r['classification'] == 'construction' and r['group'] in [group, 'SHARED']]
        assert candidate_tasks and all(r['state'] == 'COMPLETE' for r in candidate_tasks), group
        cold = ledger.group_total(rows, group, 'construction')
        cold['registered_matrix_attention_FLOPs'] = sum(r['registered_matrix_attention_FLOPs'] for r in group_rows)
        cold['estimated_scalar_FLOPs'] = sum(r['estimated_scalar_FLOPs'] for r in group_rows)
        cold['model_algorithmic_FLOPs_including_scalar_estimates'] = cold['registered_matrix_attention_FLOPs'] + cold['estimated_scalar_FLOPs']
        cold['matrix_arithmetic_coverage_complete_for_declared_neural_phases'] = True
        cold['CPU_geometry_and_IO_are_separate_not_zero_FLOPs'] = True
        own_tasks = [r for r in candidate_tasks if r['group'] == group]
        incremental = dict(assumption='Shared raw TRAIN/TUNE prefix, original Base feedback and initial GT pairs already available',
            allocated_GPU_hours=sum(r['allocated_GPU_hours'] for r in own_tasks),
            task_ids=[r['task'] for r in own_tasks],
            registered_matrix_attention_FLOPs=sum(r['registered_matrix_attention_FLOPs'] for r in own),
            estimated_scalar_FLOPs=sum(r['estimated_scalar_FLOPs'] for r in own),
            shared_preparation_not_asserted_free=True)
        cfg = read(ROOT / 'configs' / (group + '.json'))
        wf = Path(cfg['workflow_root'])
        training = read(ROOT / group / 'costs/TRAINING_METRICS_FLOPS_REVIEW_V2.json')
        feedback = [read(p) for p in (ROOT / group / 'feedback/v1/K32/formal/launches').glob('*/COMPLETE.json')]
        assert len(feedback) == 16 and sum(r['scenes'] for r in feedback) == 85813
        measured_CPU = sum(r['worker_CPU_seconds'] + r['scoring_CPU_seconds'] for r in feedback)
        measured_CPU += sum(row['measured_rank_CPU_seconds'] for row in training['rows'])
        measured_CPU += counts[0]['recorded_worker_CPU_seconds']
        if group == 'G1_FULL_REFERENCE':
            measured_CPU += counts[1]['recorded_worker_CPU_seconds']
        prefix = read(ROOT / 'shared_prefix/raw_v2/COMPLETE.json')
        measured_CPU += sum(read(r['path'])['CPU_seconds'] + read(r['path'])['child_CPU_seconds'] for r in prefix['rank_manifests'])
        base = read(ROOT / 'shared_prefix/Base_scoring_v3/COMPLETE.json')['cost']
        measured_CPU += base['this_attempt_parent_and_children_CPU_seconds'] + base['reused_valid_scene_CPU_seconds']
        # These are actual measured process deltas; omitted startup/metric child
        # deltas are explicitly a lower bound, never filled with reserved CPU time.
        CPU_parts = []
        for label, path in [
            ('Base_official_aggregate', ROOT / 'shared_prefix/Base_scoring_aggregate_v1/COMPLETE.json'),
            ('scene_pack', ROOT / 'shared_prefix/scenes_v1/COMPLETE.json'),
            ('TRAIN_label_pack', ROOT / group / 'feedback/merged_v1/COMPLETE.json'),
            ('TUNE_F_choices', wf / 'F_choices/TUNE/formal/COMPLETE.json'),
            ('TUNE_selected_G', wf / 'selected_G_policy/TUNE/formal/COMPLETE.json'),
            ('TUNE_official_aggregate', wf / 'evaluation/formal/TUNE/COMPLETE.json')]:
            value = read(path); cost = value.get('cost', value)
            c = cost.get('CPU_seconds')
            assert c is not None, path
            if label == 'TUNE_selected_G':
                c += cost['scoring_CPU_seconds']
            measured_CPU += c; CPU_parts.append(dict(stage=label, recorded_CPU_seconds=c, source=ref(path)))
        pred = read(wf / 'predictions' / cfg['name'] / 'TRAIN_TUNE/COMPLETE.json')
        measured_CPU += pred['CPU_seconds']
        bank = read(ROOT / group / 'library/v1/COMPLETE.json')
        measured_CPU += bank['complete_fixed_algorithm_cost']['CPU_seconds']
        cache_paths = set()
        for source in prefix['rank_manifests']:
            cache_paths.update(read(source['path'])['files'].values())
        for name in ['scene', 'ego']:
            cache_paths.add(read(ROOT / 'shared_prefix/scenes_v1/COMPLETE.json')[name])
        feedback_merged = ROOT / group / 'feedback/merged_v1'
        cache_paths.update(str(p) for p in feedback_merged.iterdir() if p.suffix in ['.npy', '.npz'])
        cache_paths.add(pred['result']['path'])
        cache_bytes = sum(Path(p).stat().st_size for p in cache_paths)
        totals[group] = dict(status='PASS_DECLARED_SINGLE_METHOD_CONSTRUCTION_SCOPE',
            cold_single_method=cold, existing_shared_assets_incremental=incremental,
            final_evaluation_separate=ledger.group_total(rows, group, 'final_evaluation'),
            training_metrics=ref(ROOT / group / 'costs/TRAINING_METRICS_FLOPS_REVIEW_V2.json'),
            measured_construction_CPU_seconds_lower_bound=measured_CPU,
            CPU_process_deltas_do_not_include_all_GT_metric_workers_or_all_interpreter_setup=True,
            CPU_consumption_not_equated_to_reservation=True, component_CPU=CPU_parts,
            measured_selected_cache_bytes=cache_bytes,
            cache_footprint_scope='Actual raw packed arrays, duplicated scene/ego pack, merged own TRAIN labels/teacher/delta and own A TRAIN_TUNE summaries; raw case archives, checkpoints and external assets separate',
            one_model_one_training_seed=True, published_pretraining_not_included=True,
            cold_serial_end_to_end_wall_not_independently_measured=True,
            actual_replay_early_GT_used_identity_verified_preliminary_failure_list=True,
            logical_from_raw_protocol_requires_Base_scoring_before_GT=True)
    passed = dict(computed, status='PASS_DECLARED_BUILD_NEURAL_FLOPS_PHASE_COVERAGE',
        explicit_not_yet_covered=[], construction_group_neural_phase_coverage=required,
        final_TEST_and_TRAIN_backtest_outside_construction=True,
        fused_scalar_review=ref(ROOT / 'flops/SHORT_PROBE_COUNTS_REVIEW_V2.json'))
    save(ROOT / 'flops/PER_STAGE_FLOPS.json', passed)
    save(ROOT / 'flops/EXECUTION_COUNTS.json', dict(status='PASS_ACTUAL_INITIAL_WARM_AND_FULL_GROUP_COUNTS',
        time=stamp(), GT=counts, sources=ref(ROOT / 'flops/PER_STAGE_FLOPS.json')))
    save(ROOT / 'flops/OPERATOR_COVERAGE.json', dict(status='PASS_DECLARED_FORMULA_AND_SCALAR_ESTIMATE_COVERAGE',
        time=stamp(), original_audit=ref(ROOT / 'engineering/LOGICAL_FLOPS_COVERAGE_AUDIT_V1.json'),
        fused_review=ref(ROOT / 'flops/SHORT_PROBE_COUNTS_REVIEW_V2.json'),
        actual_A_inference=ref(ROOT / 'engineering/A_INFERENCE_ONLY_FLOPS_V3.json'),
        not_hardware_measured_FLOPs=True, small_fused_bias_masking_not_exact=True,
        communication_random_CPU_geometry_IO_excluded=True))
    ledgerpath = ROOT / 'costs/STAGE_LEDGER.jsonl'
    with ledgerpath.open('x') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    complete_rows = [r for r in rows if r['allocated_GPU_hours'] is not None]
    actual = dict(scope='Completed public DLC task allocations at accounting time, including engineering and failed attempts; DSW engineering separate, the CPU accounting task itself is in flight',
        allocated_GPU_hours=sum(r['allocated_GPU_hours'] for r in complete_rows),
        CPU_reserved_hours=sum(r['CPU_reserved_hours'] for r in complete_rows),
        no_unallocated_capacity_or_fill_counted=True, common_prefix_initial_pairs_counted_once=True)
    save(ROOT / 'costs/PER_GROUP_TOTALS.json', dict(status='PASS_B21_DECLARED_COST_BOUNDARIES_WITH_EXPLICIT_CPU_LIMITS',
        time=stamp(), groups=totals, actual_deduplicated_DLC_ledger=actual,
        published_pretraining_and_official_simulator_cache_original_cost_unknown=True,
        cold_wall_is_not_a_fresh_contiguous_experiment=True,
        actual_GPU_allocation_not_discounted_by_utilization=True, ledger=ref(ledgerpath),
        FLOPs=ref(ROOT / 'flops/PER_STAGE_FLOPS.json'), no_model_weight_or_budget_changed=True))
    print('B21_COMPLETE_DECLARED_COST_LEDGERS_READY',
        {g: dict(GPU_hours=v['cold_single_method']['allocated_GPU_hours'],
            PFLOPs=v['cold_single_method']['model_algorithmic_FLOPs_including_scalar_estimates'] / 1e15) for g, v in totals.items()}, flush=True)


if __name__ == '__main__':
    main()
