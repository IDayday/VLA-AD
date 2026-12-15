"""Join completed production receipts; never selects models or calls missing costs zero.

This is a task-local analysis. Allocation time, measured CPU body time and neural
arithmetic are different measures and remain separate. Running work stays pending.
"""
from b22_common_v1 import *
import argparse, collections
from b22_neural_costs_v4 import raw_cost


def summarize(group):
    current = ROOT/'costs/CURRENT_LEDGER_V10.json'
    ledger_bytes = current.read_bytes()
    ledger_hash = hashlib.sha256(ledger_bytes).hexdigest()
    ledger_source = ROOT/'costs/queue_ledger_snapshots'/(ledger_hash+'.json')
    ledger_source.parent.mkdir(parents=True,exist_ok=True)
    if not ledger_source.exists():
        with ledger_source.open('xb') as f:f.write(ledger_bytes)
    assert sha(ledger_source) == ledger_hash
    ledger = read(ledger_source)
    rows = [r for r in ledger['rows'] if r['group'] == group]
    by_phase = collections.defaultdict(lambda: dict(GPU_hours=0., reserved_CPU_hours=0., tasks=0, failed_tasks=0))
    for row in rows:
        b = by_phase[row['phase']]
        b['GPU_hours'] += row['GPU_hours']
        b['reserved_CPU_hours'] += row['reserved_CPU_hours']
        b['tasks'] += 1
        b['failed_tasks'] += int(row['status'] != 'COMPLETE')

    cpu = collections.defaultdict(float)
    arithmetic = collections.defaultdict(float)
    peaks = collections.defaultdict(float)
    evidence = []
    production_raw = raw_cost(group)
    if production_raw:
        cpu['necessary_preparation'] += production_raw['CPU_body_seconds']
        arithmetic['necessary_preparation'] += production_raw['PFLOPs']
        peaks['cold_prefix_per_worker_Torch_allocated_GiB'] = production_raw['peak_single_GPU_allocated_GiB']
    mining = ROOT/'cold_start'/group/'hard_mining_v2/COMPLETE.json'
    if group.endswith('NAT'):
        assert not mining.exists()
    elif mining.exists():
        d = read(mining)
        cpu['necessary_preparation'] += d['actual_CPU_seconds']
        evidence.append(ref(mining))

    terminal_raw = ROOT/'acceptance'/group/'TERMINAL_RAW_TEST_CACHE_V1.json'
    if terminal_raw.exists():
        t = read(terminal_raw)
        arithmetic['terminal_evaluation'] += t['neural_PFLOPs']
        cpu['terminal_evaluation'] += 3600*t['recorded_worker_CPU_body_hours_lower_bound']
        peaks['terminal_raw_prefix_per_worker_Torch_allocated_GiB'] = t['peak_single_GPU_allocated_GiB']
        evidence.append(ref(terminal_raw))

    training_segments = []
    for source in sorted((ROOT/'runs'/group).glob('*/*/attempts/*/COMPLETE.json')):
        d = read(source)
        if d.get('status') != 'COMPLETE_B22_NATIVE_HEAD_TRAIN_SEGMENT':
            continue
        entry = next((r for r in rows if r['task'] == source.parent.name), None)
        if entry is None:
            # A receipt may precede public process exit; queue allocation is not
            # finalized until that exit. Leave it pending until the next snapshot.
            continue
        phase = entry['phase']
        rank_rows = d['ranks']
        parent = sum(r['parent_CPU_seconds'] for r in rank_rows)
        simulation = sum(r.get('measured_reward_simulation_CPU_seconds', 0.) for r in rank_rows)
        # The reaped-child resource counter can overlap the simulation process
        # counters, and can omit still-live pools. Do not add both together.
        cpu[phase] += parent+simulation
        peaks[phase+'_allocated_GiB'] = max(peaks[phase+'_allocated_GiB'], max(r['peak_allocated_bytes']/2**30 for r in rank_rows))
        peaks[phase+'_reserved_GiB'] = max(peaks[phase+'_reserved_GiB'], max(r['peak_reserved_bytes']/2**30 for r in rank_rows))
        actual_updates = d['completed_updates']-d['starting_update']
        assert all(r['actual_updates'] == actual_updates for r in rank_rows)
        training_segments.append(dict(task=entry['task'], phase=phase,
            start_update=d['starting_update'], end_update=d['completed_updates'], actual_updates=actual_updates,
            actual_allocated_wall_hours=entry['allocated_wall_seconds']/3600,
            GPU_hours=entry['GPU_hours'], parent_CPU_hours=parent/3600,
            measured_simulation_CPU_hours=simulation/3600,
            CPU_body_lower_bound_hours=(parent+simulation)/3600,
            valid_scene_exposures=sum(r['valid_scene_exposures'] for r in rank_rows),
            padding_scene_exposures=sum(r['padded_scene_exposures'] for r in rank_rows),
            actual_exposures_per_allocated_second=sum(r['valid_scene_exposures'] for r in rank_rows)/entry['allocated_wall_seconds'],
            allocated_seconds_per_update=entry['allocated_wall_seconds']/actual_updates,
            trainable_parameters=rank_rows[0]['manifest']['trainable_parameters'],
            cached_training_resident_parameters=rank_rows[0]['manifest'].get('resident_parameters'),
            peak_single_GPU_allocated_GiB=max(r['peak_allocated_bytes']/2**30 for r in rank_rows),
            peak_single_GPU_reserved_GiB=max(r['peak_reserved_bytes']/2**30 for r in rank_rows),
            source=ref(source)))

    # Cumulative training arithmetic is taken ONCE per trial/scope chain, never
    # added across epochs or continuation receipts that include inherited work.
    chains = {}
    for path in (ROOT/'runs'/group).glob('*/*/checkpoints/*.json'):
        d = read(path)
        trial, scope = path.relative_to(ROOT/'runs'/group).parts[:2]
        if 'cumulative_training_FLOPs' not in d:
            continue
        phase = 'LR_search' if trial.startswith('LR') and scope == 'pilot' else 'formal_training' if trial == 'FORMAL_V1' and scope == 'formal' else 'engineering'
        key = (phase, trial, scope)
        if key not in chains or d['completed_updates'] > chains[key]['update']:
            chains[key] = dict(phase=phase, trial=trial, scope=scope, update=d['completed_updates'],
                cumulative_PFLOPs=d['cumulative_training_FLOPs']['total_FLOPs']/1e15, source=ref(path))
    for chain in chains.values():
        arithmetic[chain['phase']] += chain['cumulative_PFLOPs']
    g5 = read(ROOT/'acceptance/RAW_PREFIX_AND_NATIVE_EVAL_FLOPS_DSW_V1.json')['one_native_G5_trajectory']['covered_FLOPs_including_estimates']
    for path in sorted((ROOT/'evaluation'/group).glob('*/COMPLETE.json')):
        d = read(path)
        if d.get('status') != 'COMPLETE_B22_NATIVE_POLICY_PREDICTIONS':
            continue
        name = d['name']
        phase = 'engineering' if 'REAL16' in name or name.startswith('DSW') else 'LR_search' if name.endswith('PANEL') else 'terminal_evaluation' if name.startswith('FINAL') else 'formal_validation'
        ranks = [read(p) for p in d['rank_receipts']]
        cpu[phase] += sum(r['CPU_seconds'] for r in ranks)
        arithmetic[phase] += d['scenes']*d['noises']*g5/1e15
        peaks[phase+'_prediction_per_worker_Torch_allocated_GiB'] = max(peaks[phase+'_prediction_per_worker_Torch_allocated_GiB'], max(r['peak_allocated_GiB'] for r in ranks))
        score = path.parent/'official_v2/COMPLETE.json'
        if score.exists():
            receipt = read(score)
            cpu[phase] += receipt['CPU_seconds_parent_and_children']
            evidence.append(ref(score))

    formal = [r for r in training_segments if r['phase'] == 'formal_training']
    final = ROOT/'selection'/group/'FINAL_SELECTION_V1.json'
    selected_prefixes = []
    if final.exists():
        selected = read(final)
        end = read(selected['full_TUNE_curve']['path'])['rows'][-1]['update']
        full_cost_source = ROOT/'selection'/group/f'BUDGET_ELIGIBILITY_THROUGH_U{end:08d}.json'
        eligibility = read(full_cost_source)
        assert eligibility['points'][-1]['update'] == end
        by_update = {r['update']:r for r in eligibility['points']}
        checkpoints = {read(p)['weights']['sha256']:read(p) for p in (ROOT/'runs'/group/'FORMAL_V1/formal/checkpoints').glob('*.json')}
        for role in ['budget_selected','budget_best_updated','sufficient_selected','sufficient_best_updated']:
            d = selected[role]
            p = by_update.get(d['update'])
            assert p is not None or d['update'] == 0
            selected_prefixes.append(dict(role=role, update=d['update'],
                public_E0_fallback=not bool(d.get('weights')),
                training_prefix_GPU_hours=p['training_prefix_GPU_hours'] if p else 0.,
                construction_and_prescribed_TUNE_prefix_GPU_hours=p['cumulative_construction_GPU_hours'] if p else 0.,
                training_prefix_PFLOPs=checkpoints[d['weights']['sha256']]['cumulative_training_FLOPs']['total_FLOPs']/1e15 if d.get('weights') else 0.,
                prefix_CPU_not_directly_recorded_no_proportional_apportionment=True,
                finding_this_weight_still_requires_reported_complete_course=True))

    record = dict(status='PARTIAL_B22_MEASURED_COST_JOIN_NOT_FINAL_ACCEPTANCE', time=stamp(), group=group,
        queue_ledger=ref(ledger_source), immutable_ledger_snapshot=True,
        completed_queue_by_phase=dict(by_phase),
        recorded_CPU_body_lower_bound_hours_by_phase={p:s/3600 for p,s in cpu.items()},
        neural_PFLOPs_by_phase_current_checkpoint_prefix=dict(arithmetic),
        training_arithmetic_chains=list(chains.values()), completed_training_segments=training_segments,
        completed_formal_training_wall_hours_sum=sum(r['actual_allocated_wall_hours'] for r in formal),
        completed_formal_actual_updates=sum(r['actual_updates'] for r in formal),
        completed_formal_valid_exposures=sum(r['valid_scene_exposures'] for r in formal),
        completed_formal_padding_exposures=sum(r['padding_scene_exposures'] for r in formal),
        TRAIN_scene_pool=85813, per_epoch_nominal_valid_draws=85813,
        peaks= dict(peaks), selected_weight_prefixes=selected_prefixes,
        final_selection_frozen=final.exists(),
        CPU_imports_launchers_and_failed_unreceipted_work_not_fully_covered=True,
        reserved_CPU_hours_are_not_CPU_consumed=True,
        cached_resident_parameters_are_not_complete_raw_image_policy_parameters=True,
        formal_training_one_process_per_GPU_Torch_peaks=True,
        multiworker_cold_and_prediction_Torch_peaks_are_per_process_not_card_aggregate=True,
        driver_context_and_simultaneous_multicopy_card_peak_not_measured_here=True,
        in_flight_training_arithmetic_may_include_more_work_than_completed_queue_time=True,
        failed_replayed_work_requires_extra_trace_review_if_any=True,
        no_double_count_of_cumulative_epoch_checkpoint_FLOPs=True,
        terminal_TEST_raw_prefix_FLOPs_pending_explicit_join=not terminal_raw.exists(),
        no_final_cost_claim_until_all_tasks_and_receipts_audited=True,
        evidence=evidence)
    out = ROOT/'costs/course_snapshots'/datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')/(group+'.json')
    save(out, record)
    print('PARTIAL_COURSE_COST_SNAPSHOT', group, str(out), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--group', required=True, choices=GROUPS)
    summarize(parser.parse_args().group)
