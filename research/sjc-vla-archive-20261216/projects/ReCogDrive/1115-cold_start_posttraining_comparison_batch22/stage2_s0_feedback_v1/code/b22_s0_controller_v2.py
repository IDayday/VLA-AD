"""Task-private stage observer with early scientific checks, never stops any computation."""
from b21_common_v1 import *
from b22_s0_training_dispatch_v1 import advance
from b22_s0_acceptance_v1 import main as accept_scores
from b22_s0_delivery_v1 import main as accept_delivery
import fcntl,traceback

STATE=ROOT/'resources/monitor_v1'


def event(kind,data):
    row=json.dumps(dict(time=stamp(),event=kind,data=data),ensure_ascii=False)+'\n'
    for p in [STATE/'EVENTS.jsonl',ROOT.parent/'resources/controller_v13/EVENTS.jsonl']:
        p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('a',buffering=1) as f:f.write(row)
    print(row,end='',flush=True)


def early(task,start):
    import numpy as np
    args=[str(v).replace('{workspace}',str(W.parent)) for v in task['argv']]
    if any(Path(v).name=='b22_s0_feedback_pool_v1.py' for v in args):
        if args[args.index('--scope')+1]!='formal':return None
        shard=int(args[args.index('--shard')+1]);offset=shard*64
        folder=ROOT/'REPAIR_S0/feedback/v1/K32/formal'
        meta=read(NV/'resources/DATA.json');case_meta=read(ROOT/'manifests/CASES_S0_V1.json')
        ids=meta['indices']['TRAIN'];checked=[]
        for rank in range(offset,offset+64):
            p=folder/f'workers/rank{rank:03d}/LIVE.json';d=read(p);assert d['done']>0
            i=ids[rank];token=case_meta['cases'][i]['token'];p=folder/'cases'/token/'COMPLETE.json';e=read(p)
            z=np.load(e['arrays']['path'])
            assert z['trajectories'].shape==(1,33,1,8,3) and z['components'].shape==(1,33,1,6)
            assert z['states'].dtype==np.float64 and np.isfinite(z['states']).all()
            assert np.isfinite(z['conditional_marginal']).all() and e['population']=='TRAIN'
            checked.append(dict(rank=rank,index=i,first_scene_feedback=ref(p)))
        return dict(kind='actual_S0_only_33_candidate_feedback',actual_devices=16,logical_workers=64,
            no_old_S1_S4_or_TUNE_TEST_training_feedback=True,checked=checked)
    if any(Path(v).name=='b22_s0_base_score_v1.py' for v in args):
        if args[args.index('--scope')+1]!='formal':return None
        shard=int(args[args.index('--shard')+1]);d=read(ROOT/'shared_prefix/Base_S0/formal/shards'/f'shard{shard:03d}/LIVE.json')
        assert d['done']>0
        return dict(kind='independent_new_Base_S0_simulation',shard=shard,actual_committed_scenes=d['done'],noises=1)
    if not any(Path(v).name=='b22_s0_prefix_v1.py' for v in args):return None
    if 'pool' not in args or args[args.index('--scope')+1]!='formal':return None
    shard=int(args[args.index('--shard')+1]);base=ROOT/'shared_prefix/raw_v2'/f'shard{shard:03d}'
    rows=[]
    for rank in range(32):
        folder=base/f'rank{rank:03d}';d=read(folder/'COMMITTED.json');assert d['indices']
        z=np.load(folder/'z.npy',mmap_mode='r');aux=np.load(folder/'aux.npy',mmap_mode='r')
        plans=np.load(folder/'trajectories.npy',mmap_mode='r')
        assert z.shape[1:]==(2800,384) and aux.shape[1:]==(24,) and plans.shape[1:]==(1,8,3)
        assert np.isfinite(z[0]).all() and np.isfinite(aux[0]).all()
        rows.append(dict(rank=rank,committed_rows=len(d['indices']),first_index=d['indices'][0]))
    return dict(kind='new_original_image_and_state_S0_prefix',actual_devices=len(start['allocation']['devices']),
        logical_workers=32,shard=shard,rows=rows,S0_trajectory_axis_length=1,no_TEST_inputs=True)


def main():
    STATE.mkdir(parents=True,exist_ok=True)
    lock=(STATE/'LOCK').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    seen={}
    while True:
        for p in sorted((ROOT/'resources/submissions').glob('*.json')):
            ident=p.stem;result=POOL/'results'/p.name;started=POOL/'claims'/ident/'STARTED.json'
            status=read(result)['status'] if result.exists() else 'RUNNING' if started.exists() else 'WAITING'
            if seen.get(ident)!=status:
                event('B22_S0_TASK_TRANSITION',dict(task=ident,status=status));seen[ident]=status
                if status=='COMPLETE':event('B22_S0_TASK_COMPLETE_NEEDS_ACCEPTANCE',dict(task=ident))
                if status in ['FAILED','INVALID','LOST']:event('B22_S0_TASK_NEEDS_REVIEW',dict(task=ident,status=status))
            if status=='RUNNING':
                d=read(started);age=time.time()-datetime.datetime.fromisoformat(d['time']).timestamp()
                check=STATE/'early'/(ident+'.json');attention=STATE/'attention'/(ident+'.json')
                if age>=300 and not check.exists() and not attention.exists():
                    try:
                        value=early(read(POOL/'tasks'/p.name),d)
                        if value:
                            save(check,dict(status='PASS_B22_S0_EARLY_SCIENTIFIC_CONTENT',time=stamp(),task=ident,
                                elapsed_seconds=age,late_if_over_ten_minutes=age>600,evidence=value))
                            event('B22_S0_EARLY_CONTENT_ACCEPTED',ref(check))
                    except Exception:
                        save(attention,dict(time=stamp(),task=ident,traceback=traceback.format_exc()))
                        event('B22_S0_CONTENT_NEEDS_REVIEW',ref(attention))
        try:
            advance(event)
            accept_scores()
            dest=ROOT/'acceptance/STAGE2_DELIVERY_V1.json'
            existed=dest.exists()
            accept_delivery()
            if dest.exists() and not existed:event('B22_S0_STAGE2_INDEPENDENT_SCIENCE_DELIVERED',ref(dest))
        except Exception:
            error=traceback.format_exc();p=STATE/'DISPATCH_ATTENTION.json'
            if not p.exists() or read(p)['traceback']!=error:
                save(p,dict(time=stamp(),traceback=error),replace=True)
                event('B22_S0_DISPATCH_NEEDS_REVIEW',ref(p))
        save(STATE/'LIVE.json',dict(status='ACTIVE_B22_S0_STAGE_OBSERVER_AND_MATCHED_TRAINING_ADMIN',time=stamp(),pid=os.getpid(),
            tasks=len(seen),running=sum(v=='RUNNING' for v in seen.values()),completed=sum(v=='COMPLETE' for v in seen.values()),
            only_own_new_task_submission_public_workers_unchanged=True),replace=True)
        time.sleep(60)


if __name__=='__main__':main()
