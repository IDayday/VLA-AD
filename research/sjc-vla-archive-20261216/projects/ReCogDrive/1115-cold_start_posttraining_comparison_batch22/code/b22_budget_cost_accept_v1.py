"""Seal a budget prefix without waiting for the ongoing training process to exit."""
from b22_common_v1 import *
import argparse
from b22_neural_costs_v4 import raw_cost


def audit(group):
    out = ROOT/'acceptance'/group/'BUDGET_COSTS_V1.json'
    proof = ROOT/'acceptance'/group/'BUDGET_FREEZE_ACCEPTANCE_V1.json'
    if out.exists() or not proof.exists():
        return
    accepted = read(proof)
    q = read(accepted['qualification']['path'])
    assert sha(accepted['qualification']['path']) == accepted['qualification']['sha256']
    edge = next((r for r in q['points'] if r['first_over_boundary']),q['points'][-1])
    checkpoint = read(edge['checkpoint']['path'])
    assert sha(edge['checkpoint']['path']) == edge['checkpoint']['sha256']
    raw = raw_cost(group)
    probe = read(ROOT/'acceptance/RAW_PREFIX_AND_NATIVE_EVAL_FLOPS_DSW_V1.json')
    eligible = [r for r in q['points'] if r['update'] <= edge['update']]
    validation_PF = len(eligible)*17475*5*probe['one_native_G5_trajectory']['covered_FLOPs_including_estimates']/1e15
    training_PF = checkpoint['cumulative_training_FLOPs']['total_FLOPs']/1e15
    total_PF = raw['PFLOPs']+training_PF+validation_PF
    paid = edge['cumulative_construction_GPU_hours']
    assert abs(paid-accepted['actual_paid_budget_prefix_GPU_hours']) < 1e-9
    assert abs(paid-sum(edge[k] for k in ['preparation_GPU_hours','training_prefix_GPU_hours','all_prescribed_TUNE_prefix_GPU_hours'])) < 1e-9
    old = ROOT/'acceptance'/group/'FINAL_COSTS_V1.json'
    if old.exists():
        d = read(old)
        assert abs(d['budget_selection_construction_PFLOPs']-total_PF) < 1e-8
        assert abs(d['budget_selection_paid_construction_GPU_hours']-paid) < 1e-8
    save(out,dict(status='PASS_B22_BUDGET_PREFIX_ALLOCATION_AND_ARITHMETIC_WITHOUT_TRAINING_EXIT',
        time=stamp(),group=group,budget_freeze=ref(proof),qualification=accepted['qualification'],
        reference_budget_GPU_hours=q['budget_GPU_hours'],actual_paid_construction_GPU_hours=paid,
        actual_overrun_GPU_hours=max(0.,paid-q['budget_GPU_hours']),
        actual_overrun_percent=max(0.,100*(paid/q['budget_GPU_hours']-1)),
        preparation_GPU_hours=edge['preparation_GPU_hours'],
        training_prefix_GPU_hours=edge['training_prefix_GPU_hours'],
        training_prefix_wall_hours=edge['training_prefix_GPU_hours']/16,
        prescribed_complete_TUNE_GPU_hours=edge['all_prescribed_TUNE_prefix_GPU_hours'],
        construction_PFLOPs=total_PF,preparation_PFLOPs=raw['PFLOPs'],
        training_PFLOPs=training_PF,complete_TUNE_PFLOPs=validation_PF,
        formal_updates_through_budget_edge=edge['update'],
        training_call_counts=checkpoint['cumulative_training_FLOPs']['counts'],
        all_prescribed_TUNE_points_through_edge=len(eligible),
        selected_weight_prefix_is_not_the_cost_of_finding_it=True,
        cost_scope_excludes_LR_search_engineering_and_terminal_reported_separately=True,
        CPU_geometry_communication_RNG_IO_excluded_from_neural_FLOPs=True,
        checkpoint_prefix_CPU_not_directly_recorded_no_false_apportionment=True,
        allocation_includes_loading_saving_and_waiting_no_utilization_discount=True,
        no_full_training_end_dependency=True,no_TEST_scores_read=True,
        raw_cost_sources=raw['sources'],arithmetic_probe=ref(ROOT/'acceptance/RAW_PREFIX_AND_NATIVE_EVAL_FLOPS_DSW_V1.json')))
    print('B22_BUDGET_PREFIX_COST_ACCEPTED',group,paid,total_PF,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser();p.add_argument('--group',required=True,choices=GROUPS)
    audit(p.parse_args().group)
