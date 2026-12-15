"""Apply frozen TUNE course rule, queue terminal evals; no new science/grid."""
from cpt_common_v1 import *
import fcntl


if __name__=='__main__':
    assert read(ROOT/'engineering/evaluation_parallel_true16_v1/COMPLETE.json')['status']=='PASS_CPT_TRUE16_EVALUATION_CONCURRENCY_AND_STRICT_PARITY'
    assert read(ROOT/'resources/train_first_schedule_v3/EVALUATION_TASK_ALIASES_V1.json')['status']=='WITHDREW_ONLY_UNCLAIMED_OWN_ROUTINE_EVALUATIONS_FOR_NEW_IDS'
    lock=(ROOT/'resources/finish_watch.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    from cpt_select_v1 import select
    from cpt_controller_v4 import plan_experiment, evaluation
    previous={}
    while True:
        summaries={}
        for exp in ['S248','S249','S250','S251']:
            select(exp)
            decision=ROOT/'analysis'/exp/'EXTENSION_DECISION_V1.json'
            if decision.exists() and read(decision)['extend_to30']:
                marker=ROOT/'resources/controller'/(exp+'_EXTENSION_QUEUED_V1.json')
                if not marker.exists():
                    plan_experiment(exp,extended=True)
                    save(marker,dict(status='QUEUED_FROZEN_RULE_EXTENSION_ONLY',time=stamp(),decision=ref(decision)))
            chosen=ROOT/'analysis'/exp/'SELECTED_V1.json'
            if not chosen.exists():
                summaries[exp]='WAIT_FULL_TUNE_CURVE'
                continue
            update=read(chosen)['chosen']['update']
            for pop in ['TRAIN','TEST']:
                evaluation(exp,update,pop,priority=-8+read(ROOT/'configs'/(exp+'.json'))['priority'])
            results=[ROOT/'evaluation'/exp/f'U{update:08d}'/p/'COMPLETE.json' for p in ['TRAIN','TUNE','TEST']]
            if all(p.exists() for p in results):
                for p,n in zip(results,[85813,17475,12146]):
                    d=read(p)
                    assert d['scenes']==n and d['full_population'] and d['exact_actual_policy_joint_EC'] and not d['engineering_only']
                summaries[exp]='FULL_THREE_POPULATIONS_READY_FOR_INDEPENDENT_AUDIT'
            else:
                summaries[exp]='SELECTED_FINAL_EVALUATIONS_QUEUED'
        if summaries!=previous:
            print(json.dumps(dict(event='CPT_COURSE_FINISH_STATE',time=stamp(),experiments=summaries)),flush=True)
            previous=summaries
        save(ROOT/'resources/finish_watch/LIVE.json',dict(status='MONITORING_FROZEN_COURSE_COMPLETION',time=stamp(),pid=os.getpid(),experiments=summaries),replace=True)
        if all(v=='FULL_THREE_POPULATIONS_READY_FOR_INDEPENDENT_AUDIT' for v in summaries.values()):
            save(ROOT/'resources/finish_watch/COMPLETE.json',dict(status='ALL_FOUR_COURSES_AND_FULL_RESULTS_READY_NOT_FINAL_ACCEPTANCE',time=stamp()))
            print('CPT_ALL_FOUR_READY_FOR_SCIENTIFIC_COST_REPORT_ACCEPTANCE',flush=True)
            break
        time.sleep(90)
