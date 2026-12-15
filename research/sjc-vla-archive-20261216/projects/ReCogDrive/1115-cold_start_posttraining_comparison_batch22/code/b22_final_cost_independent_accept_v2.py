"""Close one completed route's measured allocation/arithmetic cost boundary."""
from b22_common_v1 import *
import argparse, math

POOL = Path('/mnt/workspace/compute-pool/pools/main')


def audit(group,summary):
    final = ROOT/'selection'/group/'FINAL_SELECTION_V1.json'
    scores = ROOT/'acceptance'/group/'FINAL_SCORES_V1.json'
    out = ROOT/'acceptance'/group/'FINAL_COSTS_V1.json'
    if out.exists():
        return
    assert final.exists() and scores.exists()
    assert (ROOT/'acceptance'/group/'FROZEN_SELECTION_INDEPENDENT_V1.json').exists()
    record = read(summary)
    assert record['group'] == group and record['final_selection_frozen']
    assert record['immutable_ledger_snapshot']
    source = record['queue_ledger']
    assert sha(source['path']) == source['sha256']
    ledger = read(source['path'])
    rows = [r for r in ledger['rows'] if r['group'] == group]
    assert rows and all(r['phase'] != 'classification_pending_explicit_review' for r in rows)
    by_task = {r['task']:r for r in rows}
    for r in rows:
        a,b = read(r['source_start']['path']),read(r['source_end']['path'])
        assert sha(r['source_start']['path']) == r['source_start']['sha256']
        assert sha(r['source_end']['path']) == r['source_end']['sha256']
        elapsed = (datetime.datetime.fromisoformat(b['time'])-datetime.datetime.fromisoformat(a['time'])).total_seconds()
        assert r['allocated_wall_seconds'] == elapsed and len(a['allocation']['devices']) == r['allocated_GPUs']
        assert math.isclose(r['GPU_hours'],elapsed*r['allocated_GPUs']/3600,rel_tol=1e-12,abs_tol=1e-12)
        if 'real16' in r['task'] or 'actual16' in r['task']:
            assert r['phase'] == 'engineering'
    final_record = read(final)
    budget_eligibility = read(final_record['budget_qualification']['path'])
    end = read(final_record['full_TUNE_curve']['path'])['rows'][-1]['update']
    eligibility = read(ROOT/'selection'/group/f'BUDGET_ELIGIBILITY_THROUGH_U{end:08d}.json')
    assert eligibility['points'][-1]['update'] == end
    phases = record['completed_queue_by_phase']
    construction = sum(phases[p]['GPU_hours'] for p in ['necessary_preparation','formal_training','formal_validation'])
    assert abs(construction-eligibility['points'][-1]['cumulative_construction_GPU_hours']) < 1e-8
    training = [r for r in rows if r['phase'] == 'formal_training']
    assert training and all(r['status'] == 'COMPLETE' for r in training), 'failed_formal_requires_extra_replay_FLOPs_audit'
    segments = [r for r in record['completed_training_segments'] if r['phase'] == 'formal_training']
    assert {r['task'] for r in training} == {r['task'] for r in segments}
    for r in segments:
        p = ROOT/'acceptance'/group/'formal_segments'/(r['task']+'.json')
        assert read(p)['status'] == 'PASS_B22_FORMAL_SEGMENT_ALL_RANK_EXACT_SAMPLING_LR_AND_UPDATES'
        assert r['trainable_parameters'] == 33739011 and r['valid_scene_exposures'] > 0
    assert sum(r['actual_updates'] for r in segments) == eligibility['points'][-1]['update']
    edge = next((r for r in budget_eligibility['points'] if r['first_over_boundary']),budget_eligibility['points'][-1])
    arithmetic = record['neural_PFLOPs_by_phase_current_checkpoint_prefix']
    raw_PF = arithmetic['necessary_preparation']
    g5 = read(ROOT/'acceptance/RAW_PREFIX_AND_NATIVE_EVAL_FLOPS_DSW_V1.json')['one_native_G5_trajectory']['covered_FLOPs_including_estimates']
    curve = read(final_record['full_TUNE_curve']['path'])['rows']
    expected_validation = len(curve)*17475*5*g5/1e15
    assert abs(arithmetic['formal_validation']-expected_validation) < 1e-8
    checkpoints = {read(p)['completed_updates']:read(p) for p in (ROOT/'runs'/group/'FORMAL_V1/formal/checkpoints').glob('*.json')}
    last_PF = checkpoints[curve[-1]['update']]['cumulative_training_FLOPs']['total_FLOPs']/1e15
    assert abs(arithmetic['formal_training']-last_PF) < 1e-8
    edge_order = next(j for j,r in enumerate(curve,1) if r['update'] == edge['update'])
    budget_PF = raw_PF+checkpoints[edge['update']]['cumulative_training_FLOPs']['total_FLOPs']/1e15+edge_order*17475*5*g5/1e15
    full_PF = raw_PF+last_PF+expected_validation
    assert not record['terminal_TEST_raw_prefix_FLOPs_pending_explicit_join']
    assert (ROOT/'acceptance'/group/'TERMINAL_RAW_TEST_CACHE_V1.json').exists()
    all_GPU = sum(r['GPU_hours'] for r in rows)
    formal_wall = sum(r['allocated_wall_seconds'] for r in training)/3600
    assert abs(formal_wall-record['completed_formal_training_wall_hours_sum']) < 1e-10
    save(out,dict(status='PASS_B22_SINGLE_ROUTE_ALLOCATION_AND_NEURAL_COST_BOUNDARIES_WITH_CPU_LIMITS',time=stamp(),group=group,
        full_scores=ref(scores),frozen_selection=ref(final),summary=ref(summary),immutable_queue_ledger=source,
        budget_reference_GPU_hours=eligibility['budget_GPU_hours'],
        budget_selection_paid_construction_GPU_hours=edge['cumulative_construction_GPU_hours'],
        budget_overrun_GPU_hours=max(0.,edge['cumulative_construction_GPU_hours']-eligibility['budget_GPU_hours']),
        budget_overrun_percent=max(0.,100*(edge['cumulative_construction_GPU_hours']/eligibility['budget_GPU_hours']-1)),
        budget_selection_construction_PFLOPs=budget_PF,
        sufficient_selection_paid_construction_GPU_hours=construction,sufficient_selection_construction_PFLOPs=full_PF,
        formal_training_GPU_hours=phases['formal_training']['GPU_hours'],formal_training_wall_hours=formal_wall,
        formal_training_PFLOPs=last_PF,LR_search_GPU_hours=phases.get('LR_search',{}).get('GPU_hours',0.),
        engineering_GPU_hours_in_task_ownership_scope=phases.get('engineering',{}).get('GPU_hours',0.),
        terminal_evaluation_GPU_hours=phases.get('terminal_evaluation',{}).get('GPU_hours',0.),
        all_completed_owned_route_GPU_hours_including_search_engineering_terminal=all_GPU,
        CPU_body_lower_bound_hours_by_phase=record['recorded_CPU_body_lower_bound_hours_by_phase'],
        selected_weight_prefix_costs=record['selected_weight_prefixes'],
        actual_formal_updates=record['completed_formal_actual_updates'],
        valid_exposures=record['completed_formal_valid_exposures'],padding_exposures=record['completed_formal_padding_exposures'],
        training_segments=segments,peaks=record['peaks'],
        same_physical_budget_and_sufficient_prefix_never_double_counted=True,
        construction_excludes_search_but_search_and_total_explicit=True,
        CPU_startup_unreceipted_failures_and_orchestration_not_fully_covered=True,
        DSW_and_cross_route_shared_engineering_separate_not_arbitrarily_apportioned=True,
        Torch_memory_scope_per_process_or_single_training_process_explicit=True,
        neural_arithmetic_not_hardware_instruction_or_bill_measurement=True,
        public_fill_and_occupied_idle_time_not_scientific_GPU_hours=True,
        does_not_release_any_node_or_finish_entire_batch=True))
    print('SINGLE_ROUTE_COST_BOUNDARY_INDEPENDENT_PASS',group,construction,full_PF,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--group',required=True,choices=GROUPS)
    parser.add_argument('--summary',required=True,type=Path)
    a = parser.parse_args()
    audit(a.group,a.summary)
