"""Build the formal course from frozen TUNE LR choice and measured cost only."""
from b22_common_v1 import *
import argparse,math,statistics
POOL=Path('/mnt/workspace/compute-pool/pools/main')

def task_cost(ident):
    s=read(POOL/'claims'/ident/'STARTED.json');e=read(POOL/'results'/(ident+'.json'))
    assert e['status']=='COMPLETE'
    sec=(datetime.datetime.fromisoformat(e['time'])-datetime.datetime.fromisoformat(s['time'])).total_seconds()
    return dict(GPU_hours=len(s['allocation']['devices'])*sec/3600,seconds=sec)

def main(group):
    selection=read(ROOT/'selection'/group/'LR_SELECTION_V1.json');best=selection['selected'];source=ROOT/'configs'/group/(best['trial']+'.json')
    cfg=read(source);slug=group.lower().replace('-','_');train_task=slug+'_'+best['trial'].split('_')[0]+'_pilot_train_v1'
    mapping=read(ROOT/'resources/SUPERSEDED_TASKS_V6.json')['mapping'];train_task=mapping.get(train_task,train_task)
    training=task_cost(train_task);pilot=read(ROOT/'runs'/group/best['trial']/'pilot/attempts'/train_task/'COMPLETE.json')
    per_update=16*max(v['training_loop_seconds'] for v in pilot['ranks'])/3600/pilot['completed_updates']
    initialization_GPUh=max(0.,training['GPU_hours']-per_update*pilot['completed_updates'])
    backend=None
    if cfg['kind']=='GRPO':
        backend=read(ROOT/'acceptance/SHARED_CPU_ANCHORS_NATIVE32_REAL16_V1.json')
        assert backend['status']=='PASS_B22_SHARED_ANCHOR_CONTINUOUS_ACTUAL16_UPDATES'
        reference=read(ROOT/'runs/B22-GRPO-NAT/LR1_R8/pilot/attempts/b22_grpo_nat_LR1_pilot_train_v1/COMPLETE.json')
        slow_reference=max(r['training_loop_seconds'] for r in reference['ranks'])/reference['completed_updates']
        slow_selected=max(r['training_loop_seconds'] for r in pilot['ranks'])/pilot['completed_updates']
        data_ratio=slow_selected/slow_reference if cfg['sampling']=='BAL' else 1.
        per_update=16*backend['steady_max_rank_seconds_per_update']*data_ratio/3600
        initialization_GPUh=backend['GPU_initialization_hours_estimate']

    panel_task=slug+'_six_LR_panel_predictions_v1'
    prediction=task_cost(mapping.get(panel_task,panel_task))
    panel_count=len(read(ROOT/'manifests/LR_TUNE_PANEL_V1.json')['indices'])
    bundle=read(ROOT/'evaluation'/group/'LR_PANEL_PREDICTIONS_V1.json')
    affine=[];parent_seconds=0.
    for row in bundle['rows']:
        record=read(row['prediction']['path']);parent_seconds+=record['wall_seconds']
        loop=max(read(p)['wall_seconds'] for p in record['rank_receipts'])
        overhead=max(0.,record['wall_seconds']-loop)
        affine.append(overhead+loop*(17475/panel_count))
    bundle_overhead_per_point=max(0.,prediction['seconds']-parent_seconds)/6
    tune_per_point=16*(statistics.mean(affine)+bundle_overhead_per_point)/3600
    initial=read(ROOT/'resources/INITIAL_TASK_GRAPH_V1.json');route=next(r for r in initial['routes'] if r['group']==group)
    prep=task_cost(route['cold_formal'])['GPU_hours']
    # BAL CPU mining is still in the build ledger; GPU-h zero does not mean free
    # CPU work. NAT never receives this stage or its labels.
    budget=read(ROOT/'manifests/G1_REFERENCE_V1.json')['budget_GPU_hours']
    epoch_cost=per_update*cfg['updates_per_epoch']+tune_per_point
    early_TUNE=2*tune_per_point if cfg['kind']=='GRPO' else 0.
    prefix_epochs=max(1,math.ceil(max(0.,budget-prep-initialization_GPUh-early_TUNE)/epoch_cost))
    prefix=prefix_epochs*cfg['updates_per_epoch']
    minimum_epochs=20 if cfg['kind']=='SFT' else 10
    target=max(prefix_epochs+6,minimum_epochs)*cfg['updates_per_epoch']
    formal=dict(cfg,trial='FORMAL_V1',search_only=False,schedule_updates=prefix,target_updates=target,
                checkpoints=([336,672] if cfg['kind']=='GRPO' else []),
                formal_initialization='original public IL; pilot optimizer and weights forbidden',
                post_prefix_schedule=[dict(epochs=3,initial_LR_multiple=.03),dict(epochs=3,initial_LR_multiple=.01)],
                more_epochs_if_full_TUNE_improves=True,no_hard_stop_at_target=True)
    path=ROOT/'configs'/group/'FORMAL_V1.json'
    if path.exists():assert read(path)==formal
    else:save(path,formal)
    save(ROOT/'resources/formal_recipes'/group/'COMPLETE.json',dict(status='FROZEN_B22_FORMAL_COURSE_BEFORE_TEST',time=stamp(),
        group=group,configuration=ref(path),LR_selection=ref(ROOT/'selection'/group/'LR_SELECTION_V1.json'),
        budget_GPU_hours=budget,preparation_GPU_hours=prep,pilot_measured_GPUh_per_update=per_update,
        full_TUNE_GPUh_per_checkpoint_estimate=tune_per_point,prefix_epochs=prefix_epochs,
        formal_initialization_GPUh_estimate=initialization_GPUh,
        TUNE_extrapolation='measured fixed startup plus per-rank processing loop scaled by scenes, not scaling startup',
        target_with_two_low_LR_windows=target,expected_prefix_GPUh=prep+initialization_GPUh+early_TUNE+prefix_epochs*epoch_cost,
        boundary_is_estimate_final_eligibility_uses_actual_cost=True,
        shared_CPU_anchor_backend=backend,
        BAL_throughput_scaled_by_measured_slow_backend_ratio=cfg['kind']=='GRPO' and cfg['sampling']=='BAL',
        tests_read_for_recipe=False,parameter_or_optimizer_from_pilot_used=False,
        does_not_claim_convergence_without_all_full_TUNE_curves=True))
    print('B22_FORMAL_RECIPE_FROZEN',group,cfg['initial_lr'],prefix_epochs,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--group',required=True);a=p.parse_args();main(a.group)
