"""Preserve raw V1 costs, clarify bundled main F time and archive hardware.

No model execution. Different resource-time and allocation boundaries remain
separate; the word training does not silently absorb GT/label preparation.
"""
from vp_common_v2 import *
import argparse,copy

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--preflight',action='store_true');a=parser.parse_args()
    source=ROOT/'analysis'/('COST_PREFLIGHT_two_complete_v1.json' if a.preflight else 'VLM_PER_RECIPE_COST_COMPARISON_V1.json')
    raw=read(source)
    if not a.preflight:assert raw['status']=='PASS_PER_RECIPE_TRAINING_AND_SHARED_WORKFLOW_COSTS' and raw['model_count']==20
    mainpath=ROOT/'analysis/MAIN_WORKFLOW_COST_RECONSTRUCTION_V2.json';maincost=read(mainpath)
    assert maincost['status']=='PASS_TRACEABLE_MAIN_TRAINING_TASK_AND_SHARED_CONSTRUCTION_BOUNDARIES'
    hardwarepath=ROOT/'analysis/COST_ACCELERATOR_IDENTITIES_V1.json';hardware=read(hardwarepath)
    archivespath=ROOT/'analysis/COST_ACCELERATOR_IDENTITY_SNAPSHOTS_V1.json';archives=read(archivespath)
    assert archives['status']=='PASS_BYTE_IDENTICAL_OWN_ARCHIVES_OF_PUBLIC_HARDWARE_RECORDS'
    for item in archives['records']:assert sha(item['archive']['path'])==item['original']['sha256']==item['archive']['sha256']
    node_models={x['node']:sorted(set(x['GPU_names'])) for x in hardware['current_nodes']}
    data=copy.deepcopy(raw);data['source_v1']=ref(source);data['time']=stamp()
    data['main_recipe_cost_source']=ref(mainpath)
    data['main_A3F_training_containing_tasks_allocated_GPU_hours']=data.pop('main_A3F_parameter_training_allocated_GPU_hours')
    data['main_F_task_includes_inline_validation_and_final_evaluation']=True
    data['main_F_pure_update_time_not_separately_measured']=True
    data['accelerator_identity_source']=ref(hardwarepath);data['hardware_archives']=ref(archivespath)
    for row in data['rows']:
        old='marginal_training_GPUh_over_main_A3F_GPUh'
        row['control_completed_training_GPUh_over_main_training_containing_task_GPUh']=row.pop(old)
        row['ratio_is_not_full_cold_workflow_cost_ratio']=True
        nodes={x['task']['node'] for x in row['segments']};assert nodes.issubset(node_models)
        row['accelerator_models']=sorted({name for n in nodes for name in node_models[n]})
        assert row['accelerator_models']==['PPU-ZW810E']
        for part in row['segments']:
            task=part['task'];spec=read(task['task_spec']['path']);res=spec['resources']
            assert res['gpus']==task['allocated_GPUs'] and res['cpus']==task['reserved_CPUs']
            task['reserved_memory_GiB']=res['memory_gb']
            task['reserved_memory_GiB_hours']=task['seconds']*res['memory_gb']/3600
        for field,parts in [('completed_course',row['segments']),('selected_training_prefix',[s for s in row['segments'] if s['segment']<=row['selected_segment']])]:
            row[field]['reserved_memory_GiB_hours']=sum(s['task']['reserved_memory_GiB_hours'] for s in parts)
            row[field]['host_peak_memory_not_recorded']=True
    data['units_and_limits'] += [
        'Main A3/F number denotes training-containing tasks; F also performs inline TUNE and final TRAIN/TEST. Its pure optimizer time cannot be isolated.',
        'Main legacy GT/feedback accelerator type is not inferred from GPU count; do not treat those hours as hardware-normalized compute.',
        'Host memory reservation-time is separate from unrecorded actual peak host memory.',
        'Public HELLO snapshots were archived byte-identically to preserve provenance across worker restarts.'
    ]
    data['status']='PREFLIGHT_SCOPE_CORRECTED_COSTS_NOT_FINAL' if a.preflight else 'PASS_PER_RECIPE_TRAINING_AND_SHARED_WORKFLOW_COSTS'
    dest=ROOT/'analysis'/('COST_SCOPE_PREFLIGHT_V1.json' if a.preflight else 'VLM_PER_RECIPE_COST_COMPARISON_V2.json')
    save(dest,data);print('RESOURCE_COST_SCOPE_CORRECTED',len(data['rows']),str(dest),flush=True)

if __name__=='__main__':main()
