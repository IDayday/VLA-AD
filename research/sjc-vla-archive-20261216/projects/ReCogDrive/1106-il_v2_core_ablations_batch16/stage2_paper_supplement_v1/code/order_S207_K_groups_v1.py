"""Second explicit user scheduling override: RL transfer first, K32 then K8/K4."""
from pathlib import Path
import copy
import sys
from s201_actual_matching_v1 import save

ROOT=Path(__file__).resolve().parents[1];B16=ROOT.parent
sys.path.insert(0,'/mnt/workspace/compute-pool')
from poollib.common import Pool,atomic,read,stamp,digest


def main():
    pool=Pool('/mnt/workspace/compute-pool/pools/main')
    folder=ROOT/'resources/S207_K_ORDER_SCHEDULING_V1';folder.mkdir(parents=True,exist_ok=False)
    RL=B16/'extra_RL_K32_transfer_v1/resources/DELIVERY_ACCEPTANCE_V1.json'
    common=dict(path=pool.portable(RL),status='PASS_B16_RL_K32_FULL_CROSS_BENCHMARK')
    records=[]
    for index in range(3,12):
        ident=f'b16_s2_static{index:02d}_real16_v1';path=pool.path/'tasks'/(ident+'.json')
        library=read(read(ROOT/f'resources/static{index:02d}_TASK_GRAPH_V1.json')['library']['path']);K=library['K']
        lock=pool.path/'claims'/ident;lock.mkdir(exist_ok=False)
        try:
            assert not (pool.path/'results'/(ident+'.json')).exists()
            old=read(path);assert old['priority']==6160 and len(old['requires_status'])==1
            new=copy.deepcopy(old);new['priority']={32:6160,8:6260,4:6360}[K]
            new['requires_status'].append(common)
            if K in [8,4]:
                prior=32 if K==8 else 8
                new['requires_status'].append(dict(
                    path=pool.portable(ROOT/f'resources/S207_K{prior}_GROUP_ACCEPTANCE_V1.json'),
                    status=f'PASS_B16_S207_K{prior}_THREE_DATA_AMOUNTS'))
            record=dict(status='USER_AUTHORIZED_UNCLAIMED_SCHEDULING_OVERRIDE',time=stamp(),
                id=ident,K=K,original_task=old,revised_task=new,
                original_digest=digest(old),revised_digest=digest(new),
                changed_fields=['priority','requires_status'],scientific_fields_unchanged=True)
            atomic(folder/(ident+'.json'),record,exclusive=True);atomic(path,new)
            pool.event('USER_SCHEDULING_OVERRIDE',ident,'RL K32 transfer before S207; K32 then K8 then K4',
                       audit=pool.portable(folder/(ident+'.json')))
            records.append(dict(id=ident,K=K,priority=new['priority'],requires_status=new['requires_status']))
        finally:lock.rmdir()
    save(ROOT/'resources/S207_K_ORDER_SCHEDULING_V1.json',dict(
        status='S207_K32_THEN_K8_THEN_K4_WITH_RL_TRANSFER_PREREQUISITE',time=stamp(),
        tasks=records,RL_transfer_required=common,other_remaining_experiments_still_before_S207=True,
        no_running_task_or_public_scheduler_changed=True,all_nine_libraries_retained=True))
    print('S207_ALL_NINE_ORDERED_K32_K8_K4_RL_TRANSFER_FIRST',flush=True)


if __name__=='__main__':main()
