"""Read-only reconstruction of the frozen main recipe's measured cost components.

Retains shared two-dose cache as shared: never silently splits it by two.
Task GPU/CPU reservation-time differs from worker-case wall and kernel utilization.
"""
from vp_common_v2 import *

def task_cost(pool,ident,legacy=False):
    task=pool/'tasks'/(ident+'.json');start=pool/'claims'/ident/'STARTED.json';end=pool/'results'/(ident+'.json')
    assert task.exists() and start.exists() and end.exists(),(ident,task.exists(),start.exists(),end.exists())
    a,b,d=read(start),read(end),read(task);assert b['status']=='COMPLETE' and b['task']==ident
    seconds=(datetime.datetime.fromisoformat(b['time'])-datetime.datetime.fromisoformat(a['time'])).total_seconds();assert seconds>=0
    g=d['resources']['gpu_count' if legacy else 'gpus'];c=d['resources']['cpu_count' if legacy else 'cpus']
    expected=b.get('task_sha256')
    return dict(task=ident,seconds=seconds,allocated_GPUs=g,reserved_CPUs=c,allocated_GPU_hours=seconds*g/3600,
        reserved_CPU_hours=seconds*c/3600,start_time=a['time'],end_time=b['time'],task_spec=ref(task),started=ref(start),result=ref(end),
        task_metadata_hash_matches_result=(sha(task)==expected) if expected else None,
        accelerator_model_not_inferred_from_GPU_count=True)

def main():
    current=Path('/mnt/workspace/compute-pool/pools/main');legacy=W/'1021-representation_distillation_batch4/stage2_local_distillation/resources/shared_pool_v2'
    mainroot=W/'1106-il_v2_k32_cross_benchmark_evaluation';groups=[]
    specs=[
      ('GT_initial_3926','construction',legacy,True,[*[f'b13_r002_IL_pair_pilot{i}' for i in range(6)],*[f'b13_r003_IL_full_pairs{i}' for i in range(6)]], 'Initial pilot outputs are reused by full optimization; task reservation includes their actual loading and idle time, not double-counted per-case optimization.'),
      ('GT_A64_WARM_1557','construction',legacy,True,[f'b13_r006_IL_A64_part{i}' for i in range(6)],'All1557 unsuccessful initial cases attempted; do not charge only17 newly qualified endpoints.'),
      ('K32_space_cluster_and_six_folds_fit','construction_CPU',legacy,True,['b13_multi_IL_v2_K32_fit'],'Includes original fitted full-data bank and the same job OOF fits; not split without per-fold timing.'),
      ('K32_shared_lambda1_lambda1p5_all_population_feedback','shared_label_construction',legacy,True,[f'b13_multi_IL_v2_K32_full{i}' for i in range(16)],'Joint lambda1 and1.5, all115434cases and five noises. Shared measured total is not lambda1 standalone cost; no division by2 or population size.'),
      ('K32_feedback_merge_and_Oracle_analysis','shared_label_and_analysis_CPU',legacy,True,['b13_multi_IL_v2_K32_merge'],'Merge contains required feedback assembly and additional Oracle analysis; no artificial task-time partition.'),
      ('A3_seed27_all4epochs','parameter_training',current,False,['k32x_L1_S20261027_aux_v1'],'Same originalIL initialization, direct3, all4epochs; not only selectedweight epoch prefix.'),
      ('A3_all_population_candidate_query_cache','candidate_behavior_cache',current,False,['k32x_L1_S20261027_predict_v1'],'Contains TRAIN/TUNE/TEST predictions; separate from parameter updates.'),
      ('F_seed27_R2_all4epochs','parameter_training',current,False,['k32x_L1_S20261027_scorer_recover_v2'],'Correct actual16 F from native DrivoR initialization. Original R1 engineering failure excluded here, retained separately.')]
    for label,category,pool,old,ids,note in specs:
        rows=[task_cost(pool,i,old) for i in ids]
        groups.append(dict(stage=label,category=category,tasks=rows,allocated_GPU_hours=sum(x['allocated_GPU_hours'] for x in rows),reserved_CPU_hours=sum(x['reserved_CPU_hours'] for x in rows),summed_task_wall_seconds=sum(x['seconds'] for x in rows),
            earliest_start=min(x['start_time'] for x in rows),latest_end=max(x['end_time'] for x in rows),note=note))
    protocol=[]
    for component,folder,count,exposed in [('A3',mainroot/'workflow/runs/K32_MAIN_L1_S20261027/formal',4,32768),('F_R2',mainroot/'workflow/scorers/K32_MAIN_L1_S20261027_R2/formal',4,85813)]:
        checkpoints=[]
        for epoch in range(1,count+1):
            p=folder/f'epoch{epoch}/COMPLETE.json';d=read(p);assert d['exposed']==exposed and not d.get('engineering_only',False)
            if component=='F_R2':assert d['distributed_world']==16 and d['all_rank_weights_equal']
            checkpoints.append(ref(p))
        protocol.append(dict(component=component,epochs=count,exposures=exposed*count,scenes_per_epoch=exposed,world=16,checkpoints=checkpoints))
    gt=read(ROOT/'analysis/MAIN_GT_CASE_WALL_SUM_V1.json')
    sum_learning=sum(x['allocated_GPU_hours'] for x in groups if x['category']=='parameter_training')
    sum_shared_measured=sum(x['allocated_GPU_hours'] for x in groups)
    failed=current/'results/k32x_L1_S20261027_scorer_v1.json';failure=read(failed);assert failure['status']=='FAILED'
    result=dict(status='PASS_TRACEABLE_MAIN_RECIPE_COST_COMPONENTS_WITH_SHARED_SCOPE_LIMITS',time=stamp(),
        frozen_main=ref(B16/'resources/NEW_BASELINE.json'),stages=groups,training_protocol=protocol,
        learning_A3_plus_F_allocated_GPU_hours=sum_learning,all_listed_mixed_scope_allocated_GPU_hours=sum_shared_measured,
        all_listed_mixed_scope_reserved_CPU_hours=sum(x['reserved_CPU_hours'] for x in groups),
        GT_worker_wall_source=ref(ROOT/'analysis/MAIN_GT_CASE_WALL_SUM_V1.json'),
        GT_single_worker_per_device_source=ref(B13/'frozen_code/r002/b13_pool.py'),
        GT_A64_single_worker_per_device_source=ref(B13/'frozen_code/r006/b13_pair_strengthen.py'),
        previous_failed_F_R1_engineering=ref(failed),
        shared_feedback_doses=[1.,1.5],shared_feedback_populations=dict(TRAIN=85813,TUNE=17475,TEST=12146),
        stored_feedback_rows_per_dose=115434*33*5,feedback_source=ref(B13/'stage8_multi_experts/IL_v2/run_v1/code/b13_il_feedback.py'),
        standalone_single_dose_cold_total_is_exactly_measured=False,
        common_or_unallocated_assets=['OriginalIL pretraining and initial Base evaluation','pre-existing frozenVLM h0/driver input cache','pre-existing frozenDrivoR visual tokens and official pretraining','historical broad K/lambda/seed search and extra OOF behavior analysis','DSW debugging outside traced task intervals'],
        limitations=['Do not compare main one recipe to sum of20 controls','Do not label mixed two-dose/all-population shared budget a single-dose training cost','No silent zero-cost treatment of reused cache or teacher construction','Time allocated to GPU jobs includes CPU/scoring/IO waits; not kernel utilization','Legacy CPU-only task may occupy whole resident node, but allocated GPU count0 is not actual billing. GPU/CPU hours remain explicit task-resource-time','Summed task wall time is not end-to-end completion latency when tasks overlap','No unverified currency price conversion','Teacher-distillation standalone cost also depends on this shared teacher library; student-only cost is marginal'],
        no_GPU_or_model_computation_or_shared_asset_mutation=True)
    save(ROOT/'analysis/MAIN_WORKFLOW_COST_RECONSTRUCTION_V1.json',result)
    print('MAIN_COST_COMPONENTS_ACCEPTED','A3plusF_GPUh',sum_learning,'mixed_scope_total_GPUh',sum_shared_measured,flush=True)
    for x in groups:print('MAIN_COST_STAGE',x['stage'],x['allocated_GPU_hours'],x['reserved_CPU_hours'],flush=True)

if __name__=='__main__':main()
