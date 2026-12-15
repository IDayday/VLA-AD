"""Final per-route costs with selected repair prefixes and preserved interrupted attempts."""
from b19_common import *
from b19_allocation_record_v1 import allocation_record
from b19_science_closure_v2 import validated_aliases, canonical_task
import collections
POOL=Path('/mnt/workspace/compute-pool/pools/main')

def total(rows):
    return dict(tasks=len(rows),allocated_GPU_hours=sum(x['GPU_hours'] for x in rows),
        reserved_CPU_hours=sum(x['CPU_hours'] for x in rows),reserved_memory_GiB_hours=sum(x['memory_GiB_hours'] for x in rows),
        task_wall_seconds_sum=sum(x['seconds'] for x in rows))

def category(ident):
    if '_post_' in ident:return 'new_updated_language_and_post384_cache'
    if '_GT_initial_' in ident:return 'own_GT_initial24'
    if '_GT_A64_' in ident:return 'own_GT_A64_remaining40'
    if '_library_' in ident:return 'own_paired_space_clustering_and_centres'
    if '_feedback_' in ident:return 'own_candidate_feedback_and_merge'
    if '_teacher_collect_' in ident:return 'A3_teacher_collection'
    if '_A3_formal_S' in ident:return 'A3_formal_training'
    if '_A3_prediction_' in ident:return 'A3_all_population_prediction'
    if '_F_formal_' in ident:return 'F_training_containing_inline_evaluation'
    return 'engineering_acceptance_or_analysis'

def main():
    prior=read(VLM_SOURCE/'analysis/VLM_PER_RECIPE_COST_COMPARISON_V2.json')
    assert prior['status']=='PASS_PER_RECIPE_TRAINING_AND_SHARED_WORKFLOW_COSTS' and prior['model_count']==20
    sourcecost={x['experiment']:x for x in prior['rows']};tasks=[];global_tasks=[]
    specs={path.stem:read(path) for path in (POOL/'tasks').glob('b19_s2_*.json')}
    specs={ident:spec for ident,spec in specs.items() if spec['group']=='b19_stage2_v1'}
    aliases=validated_aliases(specs)
    reverse={new:old for old,new in aliases.items()}
    for path in sorted((ROOT/'resources/submissions').glob('*.json')):
        ident=path.stem
        assert ident in specs
        start=POOL/'claims'/ident/'STARTED.json';end=POOL/'results'/(ident+'.json')
        if not start.exists():continue
        assert end.exists(),('started_cost_scope_not_closed',ident)
        row=allocation_record(ident)
        old=ident
        while old in reverse:old=reverse[old]
        branch=next((x for x in BRANCHES if old.startswith('b19_s2_'+x.lower()+'_')),None)
        row.update(branch=branch,stage=category(old),original_task=old,
                   canonical_final_task=canonical_task(ident,aliases),
                   superseded_attempt=ident in aliases)
        if branch is None:global_tasks.append(row)
        else:tasks.append(row)
    rows=[]
    for branch in BRANCHES:
        root=branch_root(branch);full=read(root/'acceptance/FULL_RESULTS_V1.json');selected=read(root/'base/SOURCE_SELECTION_V1.json')
        old=sourcecost[selected['chosen']['experiment']]
        assert old['selected_segment']==selected['chosen']['segment']
        own=[x for x in tasks if x['branch']==branch];groups=collections.defaultdict(list)
        for x in own:groups[x['stage']].append(x)
        measured=[]
        for p in sorted((root/'workflow/cost_reports').glob('*.json')):
            d=read(p)
            if d['scope']=='formal' and d['status']=='PASS_MEASURED_UNMODIFIED_KERNEL':measured.append(dict(**d,source=ref(p)))
        a3=[x for x in measured if Path(x['kernel']['path']).name=='b13_v1_train.py'];f=[x for x in measured if Path(x['kernel']['path']).name=='b13_il_score.py']
        assert len(a3)==16 and {x['rank'] for x in a3}==set(range(16)) and len(f)==1
        assert all(x['accelerator']['device_name']=='PPU-ZW810E' for x in measured)
        prefix_path=root/'acceptance/SELECTED_REPAIR_TRAINING_PREFIX_COST_V1.json'
        prefix=read(prefix_path)
        assert prefix['status']=='PASS_SELECTED_REPAIR_TRAINING_PREFIX_AND_FULL_COURSE_ALLOCATION_COSTS'
        assert prefix['accepted_model']==ref(root/'acceptance/FULL_RESULTS_V1.json')
        stage_totals={k:total(v) for k,v in groups.items()}
        added=total(own)
        rows.append(dict(branch=branch,source_experiment=old['experiment'],source_selection=ref(root/'base/SOURCE_SELECTION_V1.json'),
            source_selected_training_prefix=old['selected_training_prefix'],source_complete_training_course=old['completed_course'],
            source_training_cost_details=old,added_repair_all_completed_task_cost=added,added_stages=stage_totals,
            repair_selected_training_prefix_allocated_GPU_hours=prefix['selected_prefix_allocated_GPU_hours'],
            repair_complete_A3_F_selected_attempts_allocated_GPU_hours=prefix['completed_A3_F_tasks_allocated_GPU_hours'],
            repair_training_prefix_evidence=ref(prefix_path),
            interrupted_attempts_included_in_added_total=True,
            source_prefix_plus_added_repair_GPU_hours=old['selected_training_prefix']['allocated_GPU_hours']+added['allocated_GPU_hours'],
            source_complete_training_plus_added_repair_GPU_hours=old['completed_course']['allocated_GPU_hours']+added['allocated_GPU_hours'],
            source_validation_and_final_evaluation_separate=old['evaluation'],
            A3_updates=4096,A3_valid_scene_exposures=131072,F_updates=5364,F_valid_scene_exposures=343252,
            A3_measured_peak_allocated_GiB=max(x['accelerator']['peak_allocated_GiB'] for x in a3),
            F_measured_peak_allocated_GiB=f[0]['accelerator']['peak_allocated_GiB'],
            measured_worker_records=measured,selected_F_epoch=full['TUNE_selected_epoch'],
            A3_measured_process_CPU_seconds=sum(x['process_CPU_seconds'] for x in a3),
            F_measured_process_CPU_seconds=sum(x['process_CPU_seconds'] for x in f),
            actual_A3_world=16,actual_F_world=1,allocated_A3_F_cards_per_task=16,
            F_update_only_time_cannot_be_separated_from_bundled_validation=True,
            existing_expert_teacher_dependency=bool(read(selected['chosen']['config']['path'])['expert_teacher_only'])))
    result=dict(status='PASS_B19_S2_PER_ROUTE_COSTS_WITH_REPAIR_PREFIXES_AND_RESOURCE_RETRIES',routes=rows,task_records=tasks,
        all_seven_exploration_cost=total(tasks),global_shared_analysis_tasks=global_tasks,global_shared_analysis_cost=total(global_tasks),
        recovery_aliases_validated=True,unstarted_superseded_tasks_have_no_allocated_cost=True,source_posttraining_cost_ledger=ref(VLM_SOURCE/'analysis/VLM_PER_RECIPE_COST_COMPARISON_V2.json'),
        existing_shared_workflow_cost_reference=ref(VLM_SOURCE/'analysis/MAIN_WORKFLOW_COST_RECONSTRUCTION_V2.json'),
        interpretation=[
            'Each row is one route plus its new repair. The sum of all seven is separate exploration cost, not one-model cost.',
            'Source selected-prefix and complete selection course both retained. Prefix is historical lineage, not optimal early stopping.',
            'Source evaluation is separate from its parameter training; new F task includes inline validation/final evaluation.',
            'All allocation hours include CPU waits, loading and checkpoints inside the task; they are not kernel utilization or money.',
            'Unrecorded old shared costs are not invented or proportionally split. Official pretraining and static caches are reused.',
            'H/T/HT source routes depend on the previous expert teacher; this dependency is not free or new independent transfer.',
            'DSW engineering/monitors and explicitly authorized non-research idle fill are separate, not model training or useful scientific work.',
            'Host process peak RSS may include shared pages and is not unique physical node memory.',
            'Sum of concurrent task walls is not calendar completion time; no equal-compute claim.'
        ],time=stamp())
    save(ROOT/'analysis/PER_ROUTE_COSTS_V2.json',result);print('B19_S2_PER_ROUTE_COSTS_WITH_PREFIXES_AND_RETRIES_PASS',len(rows),flush=True)

if __name__=='__main__':main()
