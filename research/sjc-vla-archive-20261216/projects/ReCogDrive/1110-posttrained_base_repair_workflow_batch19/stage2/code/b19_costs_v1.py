"""Per-route source-posttraining and new-repair costs; no unmeasured apportionment."""
from b19_common import *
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
    sourcecost={x['experiment']:x for x in prior['rows']};tasks=[]
    for p in sorted((ROOT/'resources/submissions').glob('*.json')):
        ident=p.stem;start=POOL/'claims'/ident/'STARTED.json';end=POOL/'results'/(ident+'.json')
        if not start.exists() or not end.exists():continue
        a,b=read(start),read(end);spec=read(POOL/'tasks'/(ident+'.json'));assert spec['group']=='b19_stage2_v1'
        sec=(datetime.datetime.fromisoformat(b['time'])-datetime.datetime.fromisoformat(a['time'])).total_seconds();assert sec>=0
        res=spec['resources'];branch=next((x for x in BRANCHES if ident.startswith('b19_s2_'+x.lower()+'_')),None);assert branch
        tasks.append(dict(task=ident,branch=branch,status=b['status'],stage=category(ident),node=b.get('node'),seconds=sec,
            GPU_hours=sec*res['gpus']/3600,CPU_hours=sec*res['cpus']/3600,memory_GiB_hours=sec*res['memory_gb']/3600,
            GPUs=res['gpus'],reserved_CPUs=res['cpus'],reserved_memory_GiB=res['memory_gb'],
            spec=ref(POOL/'tasks'/(ident+'.json')),start=ref(start),end=ref(end)))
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
        stage_totals={k:total(v) for k,v in groups.items()}
        added=total(own)
        rows.append(dict(branch=branch,source_experiment=old['experiment'],source_selection=ref(root/'base/SOURCE_SELECTION_V1.json'),
            source_selected_training_prefix=old['selected_training_prefix'],source_complete_training_course=old['completed_course'],
            source_training_cost_details=old,added_repair_all_completed_task_cost=added,added_stages=stage_totals,
            source_prefix_plus_added_repair_GPU_hours=old['selected_training_prefix']['allocated_GPU_hours']+added['allocated_GPU_hours'],
            source_complete_training_plus_added_repair_GPU_hours=old['completed_course']['allocated_GPU_hours']+added['allocated_GPU_hours'],
            source_validation_and_final_evaluation_separate=old['evaluation'],
            A3_updates=4096,A3_valid_scene_exposures=131072,F_updates=5364,F_valid_scene_exposures=343252,
            A3_measured_peak_allocated_GiB=max(x['accelerator']['peak_allocated_GiB'] for x in a3),
            F_measured_peak_allocated_GiB=f[0]['accelerator']['peak_allocated_GiB'],
            measured_worker_records=measured,selected_F_epoch=full['TUNE_selected_epoch'],
            F_update_only_time_cannot_be_separated_from_bundled_validation=True,
            existing_expert_teacher_dependency=bool(read(selected['chosen']['config']['path'])['expert_teacher_only'])))
    result=dict(status='PASS_B19_S2_PER_ROUTE_SOURCE_AND_NEW_WORKFLOW_COSTS',routes=rows,task_records=tasks,
        all_seven_exploration_cost=total(tasks),source_posttraining_cost_ledger=ref(VLM_SOURCE/'analysis/VLM_PER_RECIPE_COST_COMPARISON_V2.json'),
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
    save(ROOT/'analysis/PER_ROUTE_COSTS_V1.json',result);print('B19_S2_PER_ROUTE_COSTS_PASS',len(rows),flush=True)

if __name__=='__main__':main()
