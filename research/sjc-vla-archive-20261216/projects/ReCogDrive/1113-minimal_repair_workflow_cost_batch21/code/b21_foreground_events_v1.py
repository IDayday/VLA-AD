"""Foreground file-event bridge for the already running public-facility observers."""
from b21_common_v1 import *


def main():
    folder=ROOT/'resources/foreground_events_v1';folder.mkdir(parents=True,exist_ok=True)
    cpt=W/'1106-il_v2_core_ablations_batch16/stage2_core_posttraining_long_budget_v1'
    previous=None
    while True:
        observer=ROOT/'resources/campaign_observer_v2/LIVE.json'
        state=read(observer) if observer.exists() else dict(groups={},alerts=[])
        groups={g:dict(counts=v['counts'],running=[r['id'] for r in v['running']]) for g,v in state['groups'].items()}
        basepath=ROOT/'shared_prefix/Base_scoring_v3/LIVE.json'
        base=read(basepath) if basepath.exists() else None
        base_done=(ROOT/'shared_prefix/Base_scoring_v3/COMPLETE.json').exists()
        library={group:read(ROOT/group/'library/v1/COMPLETE.json')['status'] if (ROOT/group/'library/v1/COMPLETE.json').exists() else 'WAITING'
            for group in ['G1_FULL_REFERENCE','G2_INITIAL_ONLY']}
        value=dict(groups=groups,alerts=state['alerts'],Base_completed=base_done,Base_progress_block=base['done']//4096 if base else 0,
            libraries=library,temporary_nodes_closed=(ROOT/'resources/temporary_nodes_close_v1/COMPLETE.json').exists())
        signature=json.dumps(value,sort_keys=True)
        if signature!=previous:
            print(json.dumps(dict(event='B21_FOREGROUND_RESEARCH_STAGE',time=stamp(),**value)),flush=True);previous=signature
        save(folder/'LIVE.json',dict(status='MONITORING_WITH_FOREGROUND_TERMINAL',time=stamp(),pid=os.getpid(),**value),replace=True)
        if (ROOT/'acceptance/FINAL_DELIVERY_V1.json').exists() and (cpt/'acceptance/ALL_FOUR_REQUIRED_EXPERIMENTS_COMPLETE_V1.json').exists():
            print('ALL_B21_AND_FOUR_COURSES_ACCEPTED',flush=True);return
        time.sleep(30)


if __name__=='__main__':main()
