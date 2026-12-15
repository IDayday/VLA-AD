"""Single-route actual pool allocation costs, prefix vs whole declared course.

Nonresearch fill is a different public task group and never enters these totals.
CPU reservations are explicitly different from unmeasured process CPU time.
"""
from cpt_common_v1 import *
import argparse

POOL=Path('/mnt/workspace/compute-pool/pools/main')


def allocation(ident):
    source=POOL/'tasks'/(ident+'.json')
    spec=read(source)
    assert spec['group']==GROUP
    begin=POOL/'claims'/ident/'STARTED.json'
    if not begin.exists():
        return None
    end=POOL/'results'/(ident+'.json')
    assert end.exists(),('Cost collection requires an actual task ending',ident)
    a,b=read(begin),read(end)
    assert b['status'] in {'COMPLETE','FAILED','INVALID','LOST'}
    start=datetime.datetime.fromisoformat(a['time'])
    finish=datetime.datetime.fromisoformat(b['time'])
    # LOST may be administratively resolved later than cloud termination.
    end_evidence=ref(end)
    capped=False
    if b['status']=='LOST':
        candidates=[ROOT/'resources/new_nodes_lifecycle_v1/resource_release_v1'/a['owner']['instance_id']/'TERMINAL.json',
                    W/'1110-posttrained_base_repair_workflow_batch19/stage2/resources/replacement_nodes_v1/resource_release_v1'/a['owner']['instance_id']/'TERMINAL.json']
        for path in candidates:
            if path.exists():
                cloud=read(path)
                text=cloud.get('GmtFinishTime') or cloud.get('GmtEndTime')
                if text:
                    ending=datetime.datetime.fromisoformat(text.replace('Z','+00:00'))
                    if start<=ending<finish:
                        finish=ending
                        end_evidence=ref(path)
                        capped=True
                        break
    seconds=(finish-start).total_seconds()
    assert seconds>=0
    resources=spec['resources']
    args=spec['argv']
    training=any('cpt_train_v' in x for x in args)
    scope=args[args.index('--scope')+1] if '--scope' in args else 'formal'
    target=int(args[args.index('--target-update')+1]) if '--target-update' in args else None
    pop=args[args.index('--population')+1] if '--population' in args else None
    evaluation_update=int(args[args.index('--update')+1]) if '--update' in args else None
    return dict(task=ident,status=b['status'],node=a['owner']['node'],job=a['owner']['instance_id'],
         wall_seconds=seconds,allocated_GPU_hours=seconds*resources['gpus']/3600,
         reserved_CPU_hours=seconds*resources['cpus']/3600,
         actual_allocated_GPUs=resources['gpus'],reserved_CPUs=resources['cpus'],
         training=training,scope=scope,target_update=target,population=pop,evaluation_update=evaluation_update,
         task_spec=ref(source),start=ref(begin),end=ref(end),allocation_end_evidence=end_evidence,
         capped_at_validated_cloud_end=capped,LOST_without_exact_end_is_upper_bound=b['status']=='LOST' and not capped)


def run(exp):
    selection=read(ROOT/'analysis'/exp/'SELECTED_V1.json')
    cfg=read(ROOT/'configs'/(exp+'.json'))
    chosen=selection['chosen']['update']
    rows=[]
    for path in sorted((POOL/'tasks').glob('b16_cpt_'+exp.lower()+'_*.json')):
        row=allocation(path.stem)
        if row is not None:
            rows.append(row)
    training=[r for r in rows if r['training'] and r['scope']=='formal']
    assert training and all(r['actual_allocated_GPUs']==16 for r in training)
    prefix=[r for r in training if r['target_update']<=chosen]
    engineering=[r for r in rows if r['scope']!='formal' or 'gate16' in r['task']]
    reference=[r for r in rows if r['evaluation_update']==0]
    evaluation=[r for r in rows if not r['training'] and r not in engineering and r not in reference]
    import numpy as np
    hardware=[]
    unique_scenes=set()
    for update in sorted({r['target_update'] for r in training if r['status']=='COMPLETE'}):
        d=read(ROOT/'runs'/exp/'formal'/f'U{update:08d}_COMPLETE.json')
        assert d['world']==16
        hardware+=d['rank_statistics']
        for rank in d['rank_statistics']:
            values=np.load(rank['exposure_file']['path'],mmap_mode='r')
            unique_scenes.update(int(i) for i in np.unique(values[:,0]))
    assert hardware
    def totals(items):
        return dict(tasks=len(items),GPU_hours=sum(r['allocated_GPU_hours'] for r in items),
                    reserved_CPU_hours=sum(r['reserved_CPU_hours'] for r in items),task_wall_seconds_sum=sum(r['wall_seconds'] for r in items))
    save(ROOT/'analysis'/exp/'COSTS_V1.json',dict(status='PASS_CPT_SINGLE_ROUTE_ALLOCATED_COSTS_SEPARATE_PREFIX_COURSE_EVAL_AND_ENGINEERING',time=stamp(),
         experiment=exp,selection=ref(ROOT/'analysis'/exp/'SELECTED_V1.json'),source_seed=SEED,
         selected_training_prefix=totals(prefix),whole_training_course=totals(training),
         validation_and_final_evaluation=totals(evaluation),DLC_engineering_gates=totals(engineering),
         common_E0_reference_evaluation_charged_once=totals(reference),
         per_task=rows,updates_selected=chosen,whole_budget_epochs=selection['finished_budget_epochs'],
         effective_scenes_selected=chosen*64,nominal_epoch_scenes=85813,actual_epoch_scenes=85824,
         effective_scenes_whole=selection['finished_budget_epochs']*1341*64,
         devices=sorted({v['device'] for v in hardware}),world=16,
         unique_scenes_in_successful_attempts=len(unique_scenes),
         torch_peak_allocated_GiB=max(v['peak_GiB'] for v in hardware),
         actual_training_task_wall_seconds_sum=sum(v['wall_seconds'] for v in training),
         policy_group_candidates_whole=selection['finished_budget_epochs']*1341*64*8 if cfg['kind']=='GRPO' else 0,
         reference_BC_chains_whole=selection['finished_budget_epochs']*1341*64 if cfg['kind']=='GRPO' else 0,
         CPU_process_time_not_measured_in_these_training_scripts=True,CPU_reservation_not_actual_busy_time=True,
         reused_original_IL_and_frozen_cache_costs_not_invented=True,
         frozen_cache_identity=ref(ROOT/'acceptance/ASSET_DATA_IDENTITY_V1.json'),
         nonresearch_fill_excluded=True,not_a_monetary_bill_or_useful_compute_utilization_estimate=True,
         science_group=GROUP,shared_asset_and_original_pretraining_costs_not_silently_treated_as_measured_zero=True))
    print('CPT_COSTS_PASS',exp,totals(training),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--experiment',required=True)
    run(parser.parse_args().experiment)
