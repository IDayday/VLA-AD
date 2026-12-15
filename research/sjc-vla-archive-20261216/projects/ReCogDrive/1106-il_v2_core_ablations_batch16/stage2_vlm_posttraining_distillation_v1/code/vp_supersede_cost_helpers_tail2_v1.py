"""Retire only two unclaimed obsolete CPU helpers; keep their full history.

Argv/code/resources/scientific jobs remain unchanged. An explicit private
SUPERSEDED status condition holds the old helpers. New IDs use the expanded
trainer whitelist, preserving the final cost artifact formats and consumers.
"""
from vp_common_v2 import *
from vp_dispatch_v2 import submit
sys.path.insert(0, '/mnt/workspace/compute-pool')
from poollib.common import atomic


def main():
    assert read(ROOT/'acceptance/SECOND_DECAY_TAIL_DSW_V1.json')['status']=='PASS_SECOND_DECAY_TAIL_DSW_STATE_RESTORE'
    pool=Path('/mnt/workspace/compute-pool/pools/main')
    folder=ROOT/'resources/cost_supersession_tail2_v1'
    folder.mkdir(exist_ok=False)
    old_ids=['b16_vlm_per_recipe_cost_ledger_v1','b16_vlm_per_recipe_cost_scope_refinement_v1']
    hold=folder/'HOLD.json'
    save(hold,dict(status='SUPERSEDED_NOT_EXECUTABLE',tasks=old_ids,time=stamp(),reason='Original CPU collector does not recognize the newly activated second-tail trainer.'))
    changes=[]
    for ident in old_ids:
        path=pool/'tasks'/(ident+'.json')
        original=path.read_bytes();task=json.loads(original)
        assert task['id']==ident and task['group']==GROUP and task['resources']['gpus']==0
        assert not (pool/'claims'/ident).exists() and not (pool/'results'/(ident+'.json')).exists()
        # S227 has not been finalized, so the old full20 prerequisite cannot
        # become true during this narrowly scoped metadata replacement.
        assert read(ROOT/'selection/S227/BEST_TUNE.json')['status']!='COMPLETE_TUNE_SELECTED'
        archive=folder/(ident+'.BEFORE.json');archive.write_bytes(original)
        new=dict(task,requires_status=task['requires_status']+[dict(path=str(hold),status='EXECUTABLE_REPLACED_HELPER')])
        assert {k for k in task if task[k]!=new[k]}=={'requires_status'}
        assert path.read_bytes()==original and not (pool/'claims'/ident).exists()
        atomic(path,new)
        assert read(path)==new
        changes.append(dict(task=ident,before=ref(archive),after=ref(path),changed_fields=['requires_status'],
            argv_code_resources_and_original_conditions_unchanged=True,explicit_hold=ref(hold)))
    requirements=[(ROOT/f'acceptance/S{i}_FULL_V1.json','PASS_VLM_POSTTRAINING_FULL_SELECTED_MODEL') for i in range(226,246)]
    raw=submit('b16_vlm_per_recipe_cost_ledger_tail2_v2','vp_cost_comparison_with_tail2_v1.py',[],0,8,32,requirements=requirements,priority=99)
    refined=submit('b16_vlm_per_recipe_cost_scope_refinement_tail2_v2','vp_cost_scope_refine_v1.py',[],0,8,32,after=[raw],
        requirements=[(ROOT/'analysis/VLM_PER_RECIPE_COST_COMPARISON_V1.json','PASS_PER_RECIPE_TRAINING_AND_SHARED_WORKFLOW_COSTS')],priority=99)
    save(ROOT/'resources/EXPECTED_SUPERSEDED_COST_TASKS_V2.json',dict(status='OWN_OBSOLETE_CPU_HELPERS_REPLACED_AND_HELD',
        superseded=old_ids,replacements=[raw,refined],changes=changes,time=stamp(),
        original_code_and_submissions_retained=True,no_other_group_nodes_global_control_or_scientific_jobs_changed=True,
        final_cost_formats_still_V1_raw_and_V2_scope=True))
    print('OWN_COST_HELPERS_REPLACED_FOR_SECOND_TAIL',raw,refined,flush=True)


if __name__=='__main__':main()
