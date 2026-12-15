"""Bounded TRAIN shards, same scalar native G5/KV sampler, S0 only."""
from b21_common_v1 import *
import argparse,subprocess


def main(a):
    devices=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',');assert len(devices)==16
    physical=read(a.physical);manifest=read(physical['cases']['path'])
    assert read(ROOT/'engineering/FEEDBACK_DSW_S0_REFERENCE_PARITY_V1.json')['status'].startswith('PASS_')
    library=read(a.library);assert library['K']==32 and library['dose']==1.
    ids=manifest['teacher32'][:128] if a.scope=='real16' else read(NV/'resources/DATA.json')['indices']['TRAIN']
    workers=16*a.processes;world=workers if a.scope!='formal' else workers*a.shards
    offset=0 if a.scope!='formal' else workers*a.shard
    base=ROOT/'REPAIR_S0/feedback/v1/K32'/a.scope
    task=os.environ.get('COMPUTE_POOL_TASK','DSW_'+str(os.getpid()))
    logs=base/'launches'/task;logs.mkdir(parents=True,exist_ok=False)
    total=sum(len(ids[rank::world]) for rank in range(offset,offset+workers))
    env=dict(os.environ,B21_LIBRARY_PATH=str(Path(a.library).resolve()),B21_PHYSICAL_INPUTS=str(Path(a.physical).resolve()),
        PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    start=time.perf_counter();children=[];observed={r:0 for r in range(offset,offset+workers)};last=-1
    try:
        for n in range(workers):
            rank=offset+n;device=devices[n%16];log=(logs/f'rank{rank:04d}.log').open('x')
            cmd=[sys.executable,'-u','-B',str(ROOT/'code/b22_s0_feedback_worker_v1.py'),
                '--scope',a.scope,'--rank',str(rank),'--world',str(world)]
            children.append((subprocess.Popen(cmd,env=dict(env,CUDA_VISIBLE_DEVICES=device,K32_PHYSICAL_DEVICE=device),
                stdout=log,stderr=subprocess.STDOUT),log,rank))
        while any(p.poll() is None for p,_,_ in children):
            bad=[dict(rank=r,code=p.returncode) for p,_,r in children if p.poll() not in [None,0]]
            if bad:
                save(logs/'ERROR.json',dict(time=stamp(),failed=bad,other_workers_left_to_commit=True))
            for _,_,rank in children:
                folder=base/f'workers/rank{rank:03d}';done=folder/'COMPLETE.json';live=folder/'LIVE.json'
                if done.exists():observed[rank]=max(observed[rank],read(done)['scenes'])
                elif live.exists():observed[rank]=max(observed[rank],read(live)['done'])
            value=sum(observed.values());assert value<=total
            if value>last:progress(value,total,'B22_S0_feedback_'+a.scope);last=value
            time.sleep(5)
        errors=[dict(rank=r,code=p.wait()) for p,_,r in children if p.wait()!=0]
        assert not errors,errors
    finally:
        for _,f,_ in children:f.close()
    rows=[read(base/f'workers/rank{r:03d}/COMPLETE.json') for _,_,r in children]
    assert sum(r['scenes'] for r in rows)==total
    save(logs/'COMPLETE.json',dict(status='COMPLETE_B22_S0_FEEDBACK_POOL',time=stamp(),scope=a.scope,
        devices=16,processes_per_GPU=a.processes,world=world,indices=[i for r in rows for i in r['indices']],
        scenes=total,noises=1,candidates=33,actual_G5_calls=sum(r['original_G5_calls'] for r in rows),
        newly_scored_non_Base_trajectories=sum(r['new_scoring_candidate_trajectories'] for r in rows),
        wall_seconds=time.perf_counter()-start,
        worker_CPU_seconds=sum(r['worker_CPU_seconds'] for r in rows),
        scoring_children_CPU_seconds=sum(r['scoring_children_CPU_seconds'] for r in rows),
        peak_single_worker_Torch_allocated_bytes=max(r['peak_GPU_allocated_bytes'] for r in rows),
        peak_memory_not_concurrent_card_aggregate=True,
        rank_receipts=[ref(base/f'workers/rank{r:03d}/COMPLETE.json') for _,_,r in children],
        library=ref(a.library),physical=ref(a.physical),only_TRAIN=True))
    print('B22_S0_FEEDBACK_POOL_COMPLETE',a.scope,total,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--library',required=True);p.add_argument('--physical',required=True)
    p.add_argument('--scope',choices=['formal','real16'],default='formal');p.add_argument('--shard',type=int,default=0)
    p.add_argument('--shards',type=int,default=4);p.add_argument('--processes',type=int,default=4)
    main(p.parse_args())
