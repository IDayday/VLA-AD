"""Freeze actual S0 single-method construction cost before any new TEST access."""
from b21_common_v1 import *
from fractions import Fraction

B21=W/'1113-minimal_repair_workflow_cost_batch21'


def new_task(ident,kind):
    task=POOL/'tasks'/(ident+'.json');sp=POOL/'claims'/ident/'STARTED.json';ep=POOL/'results'/(ident+'.json')
    s=read(sp);e=read(ep);assert e['status']=='COMPLETE',(ident,e)
    seconds=(datetime.datetime.fromisoformat(e['time'])-datetime.datetime.fromisoformat(s['time'])).total_seconds()
    assert seconds>=0
    return dict(task=ident,stage=kind,classification='construction',origin='new_execution',
        state=e['status'],started=s['time'],ended=e['time'],allocated_wall_seconds=seconds,
        allocated_GPU_count=len(s['allocation']['devices']),
        allocated_GPU_hours=len(s['allocation']['devices'])*seconds/3600,
        CPU_reserved_hours=len(s['allocation']['cpu_ids'])*seconds/3600,
        node=s['owner']['node'],task_definition=ref(task),source_start=ref(sp),source_result=ref(ep),
        no_utilization_discount=True,CPU_reservation_not_actual_CPU=True)


def main():
    import numpy as np
    target=ROOT/'BUDGET_REFERENCE_S0_V1.json'
    assert not target.exists()
    workflow=ROOT/'REPAIR_S0/workflow_v1';frozen=read(workflow/'F_FROZEN_SELECTION.json')
    assert frozen['all_curves_complete'] and frozen['uses_TEST'] is False
    assert not (workflow/'predictions/B21_REPAIR_S0/TEST/COMPLETE.json').exists()
    decision=read(ROOT/'acceptance/A_REUSE_DECISION_V1.json')
    assert decision['status']=='REUSE_CLEAN_G1_A_AND_PREVIEW'
    costs=[]
    keep={'P1_initial_pool','P1_merge_initial','P1_warm_pool','P1_pair_collect','P2_fixed_library','P4_A_full_training','P5_A_TRAIN_TUNE'}
    old_rows=[json.loads(v) for v in (B21/'costs/STAGE_LEDGER.jsonl').read_text().splitlines()]
    for r in old_rows:
        if r['stage'] in keep and r['classification']=='construction' and r['group'] in ['SHARED','G1_FULL_REFERENCE']:
            assert r['state']=='COMPLETE';costs.append(dict(r,origin='reused_identity_verified_original_measured_cost'))
    assert len(costs)==17,(len(costs),[r['task'] for r in costs])
    new=[]
    for p in sorted((ROOT/'resources/submissions').glob('*.json')):
        ident=p.stem
        if 'actual16' in ident:continue
        new.append(new_task(ident,'S0_'+ident.removeprefix('b22_s0_')))
    costs+=new
    # Reference graph formula factors remain valid only with the declared same
    # shapes/initialization/course. Counts below are actual new executions.
    original=read(B21/'flops/PER_STAGE_FLOPS.json')
    rows=[]
    feedback=[read(p) for p in (ROOT/'REPAIR_S0/feedback/v1/K32/formal/launches').glob('*/COMPLETE.json')]
    assert len(feedback)==4 and sum(d['scenes'] for d in feedback)==85813
    calls=sum(d['actual_G5_calls'] for d in feedback)
    assert calls==85813*32+32768
    tuneG=read(workflow/'selected_G_policy/TUNE/formal/COMPLETE.json')
    fcourse=read(workflow/'scorers/B21_REPAIR_S0/formal/B21_COST_AND_COURSE_ACCEPTANCE.json')
    assert fcourse['global_optimizer_updates']==5364 and fcourse['executed_scene_exposures']==343296
    assert fcourse['updated_parameters']==5800966
    for r in original['rows']:
        if r['group'] not in ['SHARED','G1_FULL_REFERENCE']:continue
        v=dict(r,source=ref(B21/'flops/PER_STAGE_FLOPS.json'),formula_reused_not_whole_cost_divided=True)
        n={'P0_Base_G5':85813,'P3_TRAIN_G5_completed_shards':calls,
           'P6_TUNE_unique_selected_original_G5':tuneG['cost']['original_G5_calls']}.get(r['stage'])
        if n is not None:
            v['actual_multiplier']=n
            for key in ['registered_matrix_attention_FLOPs','estimated_scalar_FLOPs']:
                z=Fraction(r[key])*Fraction(n)/Fraction(r['actual_multiplier'])
                assert z.denominator==1,(key,r['stage'],z)
                v[key]=int(z)
        rows.append(v)
    assert len(rows)==19
    matrix=sum(r['registered_matrix_attention_FLOPs'] for r in rows)
    scalar=sum(r['estimated_scalar_FLOPs'] for r in rows)
    # CPU process deltas: measured lower bounds, never reserved CPU hours.
    cpu_parts=[]
    def cpu(label,path,keys=('CPU_seconds',)):
        d=read(path);v=d.get('cost',d)
        amount=sum(v[k] for k in keys)
        cpu_parts.append(dict(stage=label,CPU_seconds=amount,source=ref(path)))
    raw=read(ROOT/'shared_prefix/raw_v2/COMPLETE.json')
    for p in raw['rank_manifests']:
        path=p['path'] if isinstance(p,dict) else p
        d=read(path);keys=[k for k in ['CPU_seconds','child_CPU_seconds'] if k in d]
        if not keys:keys=[k for k in ['CPU_seconds','child_CPU_seconds'] if k in d.get('cost',{})]
        assert keys,path;cpu('P0_raw_rank',path,keys)
    cpu('P0_Base_S0',ROOT/'shared_prefix/Base_S0/formal/COMPLETE.json')
    cpu('P0_scene_pack',ROOT/'shared_prefix/scenes_v1/COMPLETE.json')
    for p in (ROOT/'REPAIR_S0/feedback/v1/K32/formal/launches').glob('*/COMPLETE.json'):
        cpu('P3_feedback',p,('worker_CPU_seconds','scoring_children_CPU_seconds'))
    for label,path in [('P3_label_pack',ROOT/'REPAIR_S0/feedback/merged_v1/COMPLETE.json'),
        ('P6_F_training',workflow/'scorers/B21_REPAIR_S0/formal/B21_COST_AND_COURSE_ACCEPTANCE.json'),
        ('P6_F_choices',workflow/'F_choices/TUNE/formal/COMPLETE.json'),
        ('P6_TUNE_aggregate',workflow/'evaluation/formal/TUNE/COMPLETE.json')]:cpu(label,path)
    cpu('P6_TUNE_G',workflow/'selected_G_policy/TUNE/formal/COMPLETE.json',('CPU_seconds','scoring_CPU_seconds'))
    oldcounts=read(B21/'flops/EXECUTION_COUNTS.json')
    for d in oldcounts['GT']:
        cpu_parts.append(dict(stage='reused_P1_'+d['stage'],CPU_seconds=d['recorded_worker_CPU_seconds'],
            source=ref(B21/'flops/EXECUTION_COUNTS.json'),omits_GT_metric_children=True))
    oldmetrics=read(B21/'G1_FULL_REFERENCE/costs/TRAINING_METRICS_FLOPS_REVIEW_V2.json')
    a=next(r for r in oldmetrics['rows'] if r['stage']=='A')
    cpu_parts.append(dict(stage='reused_P4_A',CPU_seconds=a['measured_rank_CPU_seconds'],
        source=ref(B21/'G1_FULL_REFERENCE/costs/TRAINING_METRICS_FLOPS_REVIEW_V2.json')))
    cpu('reused_P5_A_preview',B21/'G1_FULL_REFERENCE/workflow_v1/predictions/B21_G1_FULL_REFERENCE/TRAIN_TUNE/COMPLETE.json')
    bank=read(B21/'G1_FULL_REFERENCE/library/v1/COMPLETE.json')
    cpu_parts.append(dict(stage='reused_P2_fixed_library',CPU_seconds=bank['complete_fixed_algorithm_cost']['CPU_seconds'],
        source=ref(B21/'G1_FULL_REFERENCE/library/v1/COMPLETE.json')))
    ledger=ROOT/'costs/CONSTRUCTION_STAGE_LEDGER_V1.json'
    flops=ROOT/'costs/CONSTRUCTION_FLOPS_V1.json'
    save(ledger,dict(status='PASS_MEASURED_S0_COLD_CONSTRUCTION_ALLOCATION',time=stamp(),rows=costs,
        original_reuse_charged_at_original_measured_cost=True,new_execution_not_whole_old_cost_divided_by_five=True,
        measured_process_CPU_seconds_lower_bound=sum(r['CPU_seconds'] for r in cpu_parts),CPU_parts=cpu_parts,
        missing_interpreter_startup_and_some_GT_metric_CPU_explicit=True))
    save(flops,dict(status='PASS_ACTUAL_COUNTS_AND_IDENTITY_MATCHED_GRAPH_FACTORS',time=stamp(),rows=rows,
        matrix_attention_FLOPs=matrix,estimated_scalar_FLOPs=scalar,total_FLOPs=matrix+scalar,
        native_graphs_and_training_exposures_unchanged=True,actual_TRAIN_feedback_G5_calls=calls,
        actual_Base_G5_calls=85813,actual_TUNE_selected_G5_calls=tuneG['cost']['original_G5_calls'],
        source_formula_coverage=ref(B21/'flops/OPERATOR_COVERAGE.json'),
        CPU_geometry_SVD_clustering_IO_RNG_communication_excluded=True,
        CPU_label_noise_mean_reduction_not_neural_FLOPs=True,
        matrix_estimate_not_hardware_measured_FLOPs=True))
    gpu=sum(r['allocated_GPU_hours'] for r in costs)
    save(target,dict(status='FROZEN_B22_S0_CONSTRUCTION_AND_REQUIRED_TUNE_COST_BEFORE_TEST',time=stamp(),
        B_S0_GPU_hours=gpu,budget_GPU_hours=gpu,construction_PFLOPs=(matrix+scalar)/1e15,
        new_execution_construction_GPU_hours=sum(r['allocated_GPU_hours'] for r in new),
        reused_original_construction_GPU_hours=sum(r['allocated_GPU_hours'] for r in costs if r not in new),
        ledger=ref(ledger),FLOPs=ref(flops),F_selection=ref(workflow/'F_FROZEN_SELECTION.json'),
        A_identity=ref(ROOT/'acceptance/A_REUSE_DECISION_V1.json'),configuration=ref(ROOT/'configs/REPAIR_S0_V1.json'),
        no_TEST_read=True,final_TRAIN_TEST_engineering_search_outside_budget=True,
        first_over_checkpoint_allowed_without_percentage_cap=True,
        existing_pretrained_models_and_official_metric_cache_original_cost_unknown=True,
        cold_cost_is_measured_component_sum_not_new_serial_wall_measurement=True))
    print('B22_S0_COST_FROZEN',gpu,(matrix+scalar)/1e15,flush=True)


if __name__=='__main__':main()
