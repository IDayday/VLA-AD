"""Independent budget delivery: never waits for, interrupts, or controls long training."""
from b22_common_v1 import *
import fcntl, traceback
from b22_controller_v13 import submit, event
from b22_budget_delivery_v2 import freeze_if_ready, enqueue_terminal, accept_ready_scores
from b22_budget_cost_accept_v1 import audit as budget_cost
from b22_terminal_raw_independent_accept_v2 import audit as raw_audit
from b22_terminal_predictions_independent_accept_v2 import audit as predictions_audit
from b22_budget_report_refresh_v1 import refresh

STATE = ROOT/'resources/budget_controller_v2'


def main():
    STATE.mkdir(parents=True,exist_ok=True)
    lock = (STATE/'LOCK').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    save(STATE/'IDENTITY.json',dict(pid=os.getpid(),time=stamp(),entry=ref(__file__),
        independent_of_sufficient_course=True,no_GPU_work=True),replace=True)
    while True:
        outcome = []
        for group in GROUPS:
            try:
                freeze_if_ready(group,event)
                enqueue_terminal(group,submit,event)
                budget_cost(group)
                raw_audit(group)
                predictions_audit(group)
                accept_ready_scores(group,event)
                folder = ROOT/'acceptance'/group
                outcome.append(dict(group=group,budget_frozen=(folder/'BUDGET_FREEZE_ACCEPTANCE_V1.json').exists(),
                    TEST_accepted=(folder/'BUDGET_TEST_V1.json').exists() or (folder/'BUDGET_SCORES_V1.json').exists(),
                    all_populations_accepted=(folder/'BUDGET_SCORES_V1.json').exists()))
            except Exception:
                error = traceback.format_exc()
                path = STATE/(group+'_ATTENTION.json')
                if not path.exists() or read(path)['traceback'] != error:
                    save(path,dict(time=stamp(),group=group,traceback=error),replace=True)
                    event('B22_BUDGET_DELIVERY_NEEDS_REVIEW',dict(group=group,traceback=error))
                outcome.append(dict(group=group,status='NEEDS_REVIEW'))
        try:
            refresh()
        except Exception:
            error = traceback.format_exc()
            path = STATE/'REPORT_ATTENTION.json'
            if not path.exists() or read(path)['traceback'] != error:
                save(path,dict(time=stamp(),traceback=error),replace=True)
                event('B22_BUDGET_REPORT_NEEDS_REVIEW',dict(traceback=error))
        save(STATE/'LIVE.json',dict(status='ACTIVE_INDEPENDENT_BUDGET_DELIVERY',time=stamp(),
            pid=os.getpid(),routes=outcome,no_sufficient_training_dependency=True,
            running_training_and_public_scheduler_unchanged=True),replace=True)
        time.sleep(30)


if __name__ == '__main__':
    main()
