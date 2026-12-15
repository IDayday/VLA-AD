"""Monitor the actual new CPT namespace; B19 health closes with its own report."""
from cpt_common_v1 import *


def inspect(entry):
    normal=ROOT/entry['normal']
    if normal.exists() and read(normal).get('status')==entry['normal_status']:
        return None
    live=ROOT/entry['live']
    if not live.exists():
        return dict(role=entry['role'],reason='missing_live_receipt')
    state=read(live)
    pid=state['pid']
    proc=Path('/proc')/str(pid)
    try:
        args=(proc/'cmdline').read_bytes().decode().split('\0')
        expected=entry['script_path'] if 'script_path' in entry else str(ROOT/'code'/entry['script'])
        cwd=(proc/'cwd').resolve()
        assert any((Path(x) if Path(x).is_absolute() else cwd/x).resolve()==Path(expected) for x in args if x and not x.startswith('-')),(expected,args[:4])
        age=(datetime.datetime.now(datetime.timezone.utc)-datetime.datetime.fromisoformat(state['time'])).total_seconds()
        assert age<300,age
    except (OSError,AssertionError,UnicodeError) as error:
        return dict(role=entry['role'],reason='identity_or_heartbeat',error=repr(error))
    return None


if __name__=='__main__':
    roles=[dict(role='controller',script='cpt_controller_v2.py',live='resources/controller/LIVE.json',normal='acceptance/ALL_FOUR_REQUIRED_EXPERIMENTS_COMPLETE_V1.json',normal_status='PASS_CPT_ALL_FOUR_LONG_BUDGET_EXPERIMENTS'),
           dict(role='early_content',script='cpt_first_content_watch_v1.py',live='resources/early_content/LIVE.json',normal='resources/early_content/COMPLETE.json',normal_status='PASS_ALL_FOUR_EARLY_CONTENT_CHECKS'),
           dict(role='finish',script='cpt_finish_watch_v2.py',live='resources/finish_watch/LIVE.json',normal='resources/finish_watch/COMPLETE.json',normal_status='ALL_FOUR_COURSES_AND_FULL_RESULTS_READY_NOT_FINAL_ACCEPTANCE'),
           dict(role='admission',script='cpt_node_admission_watch_v1.py',live='resources/new_node_admissions/LIVE.json',normal='resources/new_node_admissions/COMPLETE.json',normal_status='PASS_TWO_NEW_CPT_NODES_ADMITTED')]
    roles += [dict(role='new_nodes_lifecycle',script='cpt_new_nodes_utilization_v1.py',live='resources/new_nodes_lifecycle_v1/utilization_watch/LIVE.json',normal='resources/new_nodes_lifecycle_v1/utilization_watch/FINAL_LIFETIME_UTILIZATION_V1.json',normal_status='PASS_FINAL_REPLACEMENT_LIFECYCLE_MEASUREMENT'),
              dict(role='original_replacement_release',script_path='/mnt/workspace/ReCogDrive/1110-posttrained_base_repair_workflow_batch19/stage2/code/b19_replacement_release_v2.py',live='/mnt/workspace/ReCogDrive/1110-posttrained_base_repair_workflow_batch19/stage2/resources/replacement_nodes_v1/resource_release_v1/LIVE.json',normal='/mnt/workspace/ReCogDrive/1110-posttrained_base_repair_workflow_batch19/stage2/resources/replacement_nodes_v1/acceptance/RESOURCE_RELEASE_V1.json',normal_status='PASS_REPLACEMENTS_CLOSED_WITH_ACTUAL_PER_NODE_LIFECYCLE_MEASUREMENT'),
              dict(role='original_replacement_lifecycle',script_path='/mnt/workspace/ReCogDrive/1110-posttrained_base_repair_workflow_batch19/stage2/code/b19_replacement_utilization_v2.py',live='/mnt/workspace/ReCogDrive/1110-posttrained_base_repair_workflow_batch19/stage2/resources/replacement_nodes_v1/utilization_watch/LIVE.json',normal='/mnt/workspace/ReCogDrive/1110-posttrained_base_repair_workflow_batch19/stage2/resources/replacement_nodes_v1/utilization_watch/FINAL_LIFETIME_UTILIZATION_V1.json',normal_status='PASS_FINAL_REPLACEMENT_LIFECYCLE_MEASUREMENT'),
              dict(role='unified_idle_fill',script_path='/mnt/workspace/ReCogDrive/1110-posttrained_base_repair_workflow_batch19/stage2/auxiliary_gpu_fill_v1/code/fill_controller_v14_twelve_nodes.py',live='/mnt/workspace/ReCogDrive/1110-posttrained_base_repair_workflow_batch19/stage2/auxiliary_gpu_fill_v1/LIVE.json',normal='/mnt/workspace/ReCogDrive/1110-posttrained_base_repair_workflow_batch19/stage2/auxiliary_gpu_fill_v1/IDLE_CONTROLLER_COMPLETE_V14.json',normal_status='NORMAL_ALL_AUTHORIZED_NODES_STOPPED')]
    previous=None
    while True:
        issues=[issue for entry in roles if (issue:=inspect(entry))]
        if issues!=previous:
            print(json.dumps(dict(event='CPT_MONITOR_HEALTH',time=stamp(),issues=issues)),flush=True)
            previous=issues
        save(ROOT/'resources/monitor_health/LIVE.json',dict(status='HEALTHY' if not issues else 'ATTENTION',time=stamp(),pid=os.getpid(),issues=issues),replace=True)
        if (ROOT/'acceptance/ALL_FOUR_REQUIRED_EXPERIMENTS_COMPLETE_V1.json').exists():
            break
        time.sleep(60)
