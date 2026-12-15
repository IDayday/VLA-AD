"""Preserve progress, or retire already-terminal nodes. Never calls StopJob."""
from b19_common import *
from b19_release_nodes_v1 import authorized,cloud,TERMINAL,CLI,POOL
import argparse,subprocess
from concurrent.futures import ThreadPoolExecutor
FOLDER=ROOT/'resources/resource_limit_handoff_v3'

def snapshot_progress(label='snapshot'):
    rows=authorized();public=read(ROOT/'resources/public_observer_v1/LIVE.json')
    per_branch=[]
    for branch in BRANCHES:
        root=branch_root(branch);accepted=root/'acceptance/FULL_RESULTS_V1.json'
        stages={}
        found_predictions=list((root/'workflow/predictions').glob('*/formal/COMPLETE.json'))
        for name,path in [('Base',root/'base/COMPLETE.json'),('Initial_GT',root/'pairs/FULL_INITIAL_ACCEPTANCE_V1.json'),
            ('A64',root/'pairs/FULL_A64_ACCEPTANCE_V1.json'),('library',root/'library/COMPLETE.json'),('A3',root/'acceptance/A3_FORMAL_V1.json'),
            ('A3_prediction',found_predictions[0] if len(found_predictions)==1 else root/'workflow/predictions/NO_UNIQUE_COMPLETION_FOUND')]:
            stages[name]=dict(exists=path.exists(),path=str(path),reference=ref(path) if path.exists() else None)
        stages['A3_prediction']['all_matching_completions']=[ref(p) for p in found_predictions]
        checkpoint=[]
        for category in ['runs','scorers']:
            for p in (root/'workflow'/category).glob('*/formal/epoch*/COMPLETE.json'):
                q=read(p);checkpoint.append(dict(path=str(p),reference=ref(p),epoch=q.get('epoch'),weights=q.get('weights'),
                    weights_file=str(p.parent/'weights.pt'),weights_file_exists=(p.parent/'weights.pt').exists(),note='completed checkpoint/evaluation receipt, not automatic full model acceptance'))
        per_branch.append(dict(branch=branch,full_accepted=accepted.exists(),full_result=ref(accepted) if accepted.exists() else None,
            stages=stages,completed_training_receipts=checkpoint))
    frontends=[]
    b16=W/'1106-il_v2_core_ablations_batch16'
    for name in ['stage2_random_pair_differences_v1','stage2_random_group_free_v1']:
        folder=b16/name;p=folder/'acceptance/FULL_WORKFLOW_COMPLETE_V1.json';models=[]
        for m in read(folder/'resources/MODELS_V1.json')['models']:
            cfg=read(m['config']);run=Path(cfg['workflow_root']);records=[]
            for category in ['runs','scorers']:
                for q in (run/category/cfg['name']/'formal').glob('epoch*/COMPLETE.json'):
                    records.append(dict(path=str(q),reference=ref(q)))
            accepted=b16/'accepted'/(cfg['name']+'.json')
            models.append(dict(construction_seed=m['construction_seed'],configuration=ref(m['config']),library=ref(m['library']),
                full_model_accepted=accepted.exists(),full_acceptance=ref(accepted) if accepted.exists() else None,
                completed_training_receipts=records,individual_feedback_case_commits_retained_in=m['folder']))
        frontends.append(dict(scope=name,full_accepted=p.exists(),acceptance=ref(p) if p.exists() else None,models=models))
    replacement=ROOT/'resources/replacement_nodes_v1'
    replacement_state={}
    for key,path in [('authorization',replacement/'AUTHORIZATION_V1.json'),('admitted_nodes',replacement/'ACTIVE_NODES.json'),('lifecycle_measurement',replacement/'utilization_watch/LIFETIME_LATEST_V1.json'),('public_queue_state',replacement/'queue_watch_v1/STATE.json')]:
        replacement_state[key]=dict(path=str(path),snapshot=read(path)) if path.exists() else dict(path=str(path),exists=False)
    all_done=all(b['full_accepted'] for b in per_branch) and all(b['full_accepted'] for b in frontends)
    out=FOLDER/(label+'_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S')+'.json')
    save(out,dict(status='SAVED_ACTUAL_PROGRESS_SNAPSHOT_NOT_AN_EXPERIMENT_COMPLETION_CLAIM',time=stamp(),
        authorized_jobs=[r['job'] for r in rows],public_snapshot_time=public['time'],public_tasks=public['tasks'],public_nodes=public['nodes'],
        per_branch=per_branch,random_frontend_controls=frontends,replacement_node_state=replacement_state,old_six_termination_does_not_end_overall_science=True,all_scientific_scopes_have_full_acceptances=all_done,
        incomplete_cases_and_checkpoints_not_deleted_or_rewritten=True,no_cloud_or_queue_mutations=True,
        last_reported_progress_is_not_substituted_for_complete_population_acceptance=True))
    print('B19_RESOURCE_LIMIT_PROGRESS_SAVED',str(out),flush=True);return out

def retire_terminal():
    rows=authorized()
    with ThreadPoolExecutor(6) as executor:states=list(executor.map(cloud,[r['job'] for r in rows]))
    assert all(v['Status'] in TERMINAL for v in states),'At least one node still running: no retirement and absolutely no StopJob here'
    public=read(ROOT/'resources/public_observer_v1/LIVE.json')
    old_names={row['node'] for row in rows};unresolved=[]
    for node in public['nodes']:
        if node['node'] not in old_names:continue
        for task in node.get('tasks',[]):
            result=POOL/'results'/(task['id']+'.json')
            if not result.exists():unresolved.append(task['id'])
    assert not unresolved,('Resolve confirmed-dead claims with the public facility before metadata retirement',unresolved)
    saved=snapshot_progress('cloud_terminal');before=FOLDER/'CLOUD_TERMINAL_IDENTITIES_V1.json'
    if not before.exists():save(before,dict(status='VERIFIED_ALL_SIX_ALREADY_TERMINAL_NO_STOPJOB_USED',time=stamp(),states=states,progress=ref(saved)))
    for row in rows:
        binding=read(POOL/'bindings'/(row['node']+'.json'))
        assert binding['instance_id']==row['job']
        if binding.get('status')!='RETIRED':subprocess.run([CLI,'node','retire',row['node'],'--confirm-stopped'],check=True,capture_output=True,text=True)
    # This starts the existing read-only final metric publication-lag wait and
    # ends idle filling. It does not claim all scientific tasks were completed.
    p=ROOT/'acceptance/RESOURCE_CLOUD_STOPPED_V2.json'
    if not p.exists():save(p,dict(status='PASS_VERIFIED_ALREADY_TERMINAL_SIX_NODE_RESOURCE_IDENTITIES',time=stamp(),states=states,
        progress_snapshot=ref(saved),this_script_never_called_StopJob=True,
        scientific_completion=read(saved)['all_scientific_scopes_have_full_acceptances'],
        under75_nodes_must_be_reported_truthfully=True,queue_and_partial_outputs_retained=True))
    print('B19_ALREADY_TERMINAL_NODES_RETIRED_PROGRESS_RETAINED',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['snapshot','retire-terminal']);a=p.parse_args()
    snapshot_progress() if a.mode=='snapshot' else retire_terminal()
