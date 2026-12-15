"""Bounded recovery of this campaign's private DSW observers only.

Never launches/retries science, restarts workers, changes global scheduling, or
kills an existing process. Every recovered child remains under this foreground
supervisor and is awaited. Normal completed observers are never restarted.
"""
from cpt_common_v1 import *
import fcntl, subprocess, collections

S=W/'1110-posttrained_base_repair_workflow_batch19/stage2'
PAIR=S/'resources/replacement_nodes_v1'
NEW=ROOT/'resources/new_nodes_lifecycle_v1'
AUX=S/'auxiliary_gpu_fill_v1'
SPEC=[
    dict(role='controller',script=ROOT/'code/cpt_controller_v4.py',live=ROOT/'resources/controller/LIVE.json',normal=ROOT/'acceptance/ALL_FOUR_REQUIRED_EXPERIMENTS_COMPLETE_V1.json',status='PASS_CPT_ALL_FOUR_LONG_BUDGET_EXPERIMENTS'),
    dict(role='finish',script=ROOT/'code/cpt_finish_watch_v4.py',live=ROOT/'resources/finish_watch/LIVE.json',normal=ROOT/'resources/finish_watch/COMPLETE.json',status='ALL_FOUR_COURSES_AND_FULL_RESULTS_READY_NOT_FINAL_ACCEPTANCE'),
    dict(role='new_lifecycle',script=ROOT/'code/cpt_new_nodes_utilization_v1.py',live=NEW/'utilization_watch/LIVE.json',normal=NEW/'utilization_watch/FINAL_LIFETIME_UTILIZATION_V1.json',status='PASS_FINAL_REPLACEMENT_LIFECYCLE_MEASUREMENT'),
    dict(role='new_release',script=ROOT/'code/cpt_new_nodes_release_v1.py',live=NEW/'resource_release_v1/LIVE.json',normal=NEW/'acceptance/RESOURCE_RELEASE_V1.json',status='PASS_REPLACEMENTS_CLOSED_WITH_ACTUAL_PER_NODE_LIFECYCLE_MEASUREMENT'),
    dict(role='previous_lifecycle',script=S/'code/b19_replacement_utilization_v2.py',live=PAIR/'utilization_watch/LIVE.json',normal=PAIR/'utilization_watch/FINAL_LIFETIME_UTILIZATION_V1.json',status='PASS_FINAL_REPLACEMENT_LIFECYCLE_MEASUREMENT'),
    dict(role='previous_release',script=S/'code/b19_replacement_release_v2.py',live=PAIR/'resource_release_v1/LIVE.json',normal=PAIR/'acceptance/RESOURCE_RELEASE_V1.json',status='PASS_REPLACEMENTS_CLOSED_WITH_ACTUAL_PER_NODE_LIFECYCLE_MEASUREMENT'),
    dict(role='idle_fill',script=AUX/'code/fill_controller_v15_cost_fence.py',live=AUX/'LIVE.json',normal=AUX/'IDLE_CONTROLLER_COMPLETE_V15.json',status='NORMAL_ALL_AUTHORIZED_NODES_STOPPED'),
]


EXTRA=ROOT/'resources/additional_nodes_lifecycle_v1'
SPEC.extend([
    dict(role='additional_admission',script=ROOT/'code/cpt_additional_two_nodes_admission_watch_v3.py',live=ROOT/'resources/additional_node_admissions/LIVE.json',normal=ROOT/'resources/additional_node_admissions/COMPLETE_V3.json',status='PASS_TWO_ADDITIONAL_CPT_NODES_ADMITTED'),
    dict(role='additional_lifecycle',script=ROOT/'code/cpt_additional_two_nodes_utilization_v3.py',live=EXTRA/'utilization_watch/LIVE.json',normal=EXTRA/'utilization_watch/FINAL_LIFETIME_UTILIZATION_V1.json',status='PASS_FINAL_REPLACEMENT_LIFECYCLE_MEASUREMENT'),
    dict(role='additional_release',script=ROOT/'code/cpt_additional_two_nodes_release_v3.py',live=EXTRA/'resource_release_v1/LIVE.json',normal=EXTRA/'acceptance/RESOURCE_RELEASE_V1.json',status='PASS_REPLACEMENTS_CLOSED_WITH_ACTUAL_PER_NODE_LIFECYCLE_MEASUREMENT'),
    dict(role='private_health',script=ROOT/'code/cpt_monitor_health_v10.py',live=ROOT/'resources/monitor_health/LIVE.json',normal=ROOT/'acceptance/ALL_FOUR_REQUIRED_EXPERIMENTS_COMPLETE_V1.json',status='PASS_CPT_ALL_FOUR_LONG_BUDGET_EXPERIMENTS'),
])


SPEC.append(dict(role='B21_public_pool_content_observer',
    script=W/'1113-minimal_repair_workflow_cost_batch21/code/b21_campaign_observe_v2.py',
    live=W/'1113-minimal_repair_workflow_cost_batch21/resources/campaign_observer_v2/LIVE.json',
    normal=ROOT/'acceptance/ALL_FOUR_REQUIRED_EXPERIMENTS_COMPLETE_V1.json',status='PASS_CPT_ALL_FOUR_LONG_BUDGET_EXPERIMENTS'))


B21=W/'1113-minimal_repair_workflow_cost_batch21'
K23=W/'1106-il_v2_core_ablations_batch16/a5_k2_k3_extension_v1'
SPEC.extend([
    dict(role='B21_first_group_content',script=B21/'code/b21_first_feedback_content_watch_v1.py',live=B21/'engineering/first_formal_feedback_v1/LIVE.json',normal=B21/'engineering/first_formal_feedback_v1/COMPLETE.json',status='PASS_B21_BOTH_GROUPS_FIRST_FORMAL_FEEDBACK_CHECKED'),
    dict(role='B21_any_F_freeze',script=B21/'code/b21_any_F_freeze_ready_watch_v1.py',live=B21/'resources/first_F_freeze_watch_v1/LIVE.json',normal=B21/'resources/FIRST_VALID_F_FREEZE_V1.json',status='PASS_ONE_B21_F_FROZEN_BY_ALL_TUNE'),
    dict(role='B21_deployment_DSW',script=B21/'code/b21_deployment_wait_dsw_v1.py',live=B21/'resources/deployment_wait_dsw_v1/LIVE.json',normal=B21/'manifests/FINAL_MODELS.json',status='PASS_B21_TWO_OWN_DEPLOYABLE_MODEL_BUNDLES'),
    dict(role='B21_final_closeout',script=B21/'code/b21_closeout_wait_v2.py',live=B21/'resources/closeout_wait_v2/LIVE.json',normal=B21/'resources/closeout_wait_v2/COMPLETE.json',status='PASS_B21_FINAL_PUBLIC_TASK_AND_REPORT_DELIVERY'),
    dict(role='K23_required_workflows',script=W/'1106-il_v2_core_ablations_batch16/code/watch_k23_complete_workflows_v2.py',live=K23/'resources/watch_v2/LIVE.json',normal=K23/'resources/RESULTS_READY_V1.json',status='PASS_K23_MODELS_ORACLES_AND_RAW_PERFORMANCE_READY'),
])


VIS=W/'1106-il_v2_core_ablations_batch16/stage2_k32_visual_ablation_v1'
SPEC.append(dict(role='VIS_raw_DSW_and_performance',script=VIS/'code/vis_raw_watch_v1.py',
 live=VIS/'resources/raw_watch_v1/LIVE.json',normal=VIS/'resources/raw_watch_v1/COMPLETE.json',
 status='PASS_BOTH_VISUAL_SCIENCE_AND_RAW_RESULTS_READY_NOT_FINAL_REPORT'))

def matches(script):
    found=[]
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        try:
            args=(proc/'cmdline').read_bytes().decode().split('\0')
            cwd=(proc/'cwd').resolve()
            if any(v and not v.startswith('-') and (Path(v) if Path(v).is_absolute() else cwd/v).resolve()==script for v in args):
                found.append(int(proc.name))
        except (OSError,UnicodeError):
            continue
    return found


def main():
    folder=ROOT/'resources/private_monitor_supervision_v13'
    folder.mkdir(parents=True,exist_ok=True)
    lock=(folder/'supervisor.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    children=[]
    restarts=collections.defaultdict(list)
    previous=None
    stage=None
    while True:
        issues=[]
        normal=[]
        for entry in SPEC:
            if entry['normal'].exists() and read(entry['normal']).get('status')==entry['status']:
                normal.append(entry['role'])
                continue
            ids=matches(entry['script'])
            if len(ids)>1:
                issues.append(dict(role=entry['role'],reason='duplicate_private_observers_no_process_stopped',pids=ids))
                continue
            if not ids:
                now=time.time()
                restarts[entry['role']]=[x for x in restarts[entry['role']] if now-x<3600]
                if len(restarts[entry['role']])>=3:
                    issues.append(dict(role=entry['role'],reason='bounded_recovery_limit_three_per_hour_requires_review'))
                    continue
                logpath=folder/f'{entry["role"]}_{time.time_ns()}.log'
                log=logpath.open('x')
                child=subprocess.Popen([sys.executable,'-u','-B',str(entry['script'])],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                children.append((child,log,entry['role']))
                restarts[entry['role']].append(now)
                save(folder/f'RESTORED_{entry["role"]}_{child.pid}.json',dict(status='RECOVERED_ONLY_ABSENT_OWN_PRIVATE_MONITOR',time=stamp(),
                     role=entry['role'],pid=child.pid,script=ref(entry['script']),log=str(logpath),
                     no_matching_process_existed=True,no_scientific_or_worker_task_launched=True))
                print('CPT_PRIVATE_MONITOR_RECOVERED',entry['role'],child.pid,flush=True)
                continue
            if entry['live'].exists():
                value=read(entry['live'])
                age=(datetime.datetime.now(datetime.timezone.utc)-datetime.datetime.fromisoformat(value['time'])).total_seconds()
                if age>300:
                    issues.append(dict(role=entry['role'],reason='live_process_with_stale_receipt_not_duplicated',pid=ids[0],age=age))
        for child,log,role in children:
            if child.poll() is not None and not log.closed:
                child.wait()
                log.close()
                print('CPT_PRIVATE_CHILD_ENDED',role,child.returncode,flush=True)
        current=ROOT/'resources/controller/LIVE.json'
        if current.exists():
            live=read(current)
            summary={e:dict(block=(v['live']['completed']//256 if v['live'] else 0),TUNE=len(v['full_TUNE'])) for e,v in live['experiments'].items()}
            if summary!=stage:
                print(json.dumps(dict(event='CPT_SUPERVISED_STAGE',time=stamp(),experiments=summary)),flush=True)
                stage=summary
        if issues!=previous:
            print(json.dumps(dict(event='CPT_PRIVATE_SUPERVISION_HEALTH',time=stamp(),issues=issues)),flush=True)
            previous=issues
        save(folder/'LIVE.json',dict(status='HEALTHY' if not issues else 'ATTENTION',time=stamp(),pid=os.getpid(),issues=issues,
             normal_completed=normal,restarts_last_hour={k:len(v) for k,v in restarts.items()},
             no_global_queue_environment_or_worker_mutations=True),replace=True)
        if len(normal)==len(SPEC):
            for child,log,_ in children:
                child.wait()
                if not log.closed:
                    log.close()
            save(folder/'COMPLETE.json',dict(status='NORMAL_ALL_OWN_SCIENCE_AND_RESOURCE_OBSERVERS_COMPLETE',time=stamp()))
            return
        time.sleep(60)


if __name__=='__main__':
    main()
