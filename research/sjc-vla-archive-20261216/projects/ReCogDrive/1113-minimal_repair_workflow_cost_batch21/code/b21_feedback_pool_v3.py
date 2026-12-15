"""Independent candidate-generation shards; four processes mean inference only."""
from b21_common_v1 import *
import argparse,subprocess

def main(a):
    a.processes=int(read(ROOT/'engineering/FEEDBACK_REAL16_V1.json')['selected_processes_per_GPU']) if not a.processes else a.processes
    library=read(a.library);K=library['K'];assert K==32 and library['dose']==1.
    physical=read(a.physical);manifest=read(physical['cases']['path']);cases=manifest['cases']
    devices=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',');assert len(devices)==(1 if a.dsw else 16)
    if a.dsw:assert a.scope.startswith('panel')
    workers=len(devices)*a.processes;world=workers if a.scope!='formal' else workers*a.shards
    offset=0 if a.scope!='formal' else workers*a.shard
    base=ROOT/library['group']/'feedback/v1'/f'K{K}'/a.scope
    logs=base/'launches'/('DSW_'+a.scope if a.dsw else os.environ['COMPUTE_POOL_TASK']);logs.mkdir(parents=True,exist_ok=False)
    go=logs/'GO.json';engineering=a.scope!='formal';start=time.perf_counter();steady=None
    env=dict(os.environ,B21_LIBRARY_PATH=str(Path(a.library).resolve()),B21_PHYSICAL_INPUTS=str(Path(a.physical).resolve()),PYTHONDONTWRITEBYTECODE='1')
    indices=manifest['teacher32'][:a.panel_scenes] if a.scope.startswith('panel') else manifest['teacher32'][:128] if a.scope=='real16' else read(NV/'resources/DATA.json')['indices']['TRAIN']
    total=sum(len(indices[rank::world]) for rank in range(offset,offset+workers));children=[];last=-1;observed={rank:0 for rank in range(offset,offset+workers)}
    for n,device in enumerate(devices*a.processes):
        rank=offset+n;log=(logs/f'rank{rank:04d}.log').open('x')
        script='b21_feedback_engineering_worker_v1.py' if engineering else 'b21_feedback_worker_v3.py'
        cmd=[sys.executable,'-u','-B',str(ROOT/'code'/script),'--scope',a.scope,'--rank',str(rank),'--world',str(world),'--panel-scenes',str(a.panel_scenes)]
        if engineering:cmd+=['--go',str(go)]
        child=subprocess.Popen(cmd,env=dict(env,CUDA_VISIBLE_DEVICES=device,K32_PHYSICAL_DEVICE=device),stdout=log,stderr=subprocess.STDOUT);children.append((child,log,rank))
    if engineering:
        import torch
        free,capacity=torch.cuda.mem_get_info();peak=capacity-free
    while any(child.poll() is None for child,_,_ in children):
        if engineering:
            ready=list((base/'parallel_ready').glob('rank*.json'))
            if not go.exists() and (len(ready)==workers or any(child.poll() not in [None,0] for child,_,_ in children)):
                steady=time.perf_counter();save(go,dict(time=stamp(),ready=len(ready),expected=workers))
            free,capacity=torch.cuda.mem_get_info();peak=max(peak,capacity-free)
        for _,_,rank in children:
            root=base/f'workers/rank{rank:03d}';done=root/'COMPLETE.json';live=root/'LIVE.json'
            if done.exists():count=read(done)['scenes']
            elif live.exists():count=read(live)['done']
            else:continue
            observed[rank]=max(observed[rank],int(count))
        count=sum(observed.values())
        if count>last:progress(count,total,'B21_feedback_'+a.scope);last=count
        time.sleep(.5 if engineering else 10)
    errors=[]
    for child,log,rank in children:
        rc=child.wait();log.close()
        if rc:errors.append(dict(rank=rank,exit_code=rc))
    assert not errors,errors
    costs=[read(base/f'workers/rank{rank:03d}/COMPLETE.json') for _,_,rank in children]
    assert sum(r['scenes'] for r in costs)==total
    elapsed=time.perf_counter()-start
    value=dict(status='COMPLETE_B21_OWN_FEEDBACK_POOL',time=stamp(),group=library['group'],scope=a.scope,library=ref(a.library),physical=ref(a.physical),
        devices=len(devices),processes_per_device=a.processes,world=world,scenes=total,full_wall_seconds=elapsed,
        allocated_GPU_hours=elapsed*len(devices)/3600,original_G5_calls=sum(r['original_G5_calls'] for r in costs),
        new_scoring_trajectories=sum(r['new_scoring_candidate_trajectories'] for r in costs),
        worker_CPU_seconds=sum(r['worker_CPU_seconds'] for r in costs),scoring_CPU_seconds=sum(r['scoring_children_CPU_seconds'] for r in costs),
        rank_receipts=[ref(base/f'workers/rank{rank:03d}/COMPLETE.json') for _,_,rank in children],
        actual_TRAIN_only=a.scope=='formal',not_A_or_F_training=True,no_fill_allowed_during_measurement=True)
    if engineering:
        value.update(steady_wall_seconds=time.perf_counter()-steady,steady_scenes_per_second=total/(time.perf_counter()-steady),
            observed_device0_peak_used_bytes=peak,device_memory_sample_interval_seconds=.5,
            worker_stats=[ref(base/f'parallel_stats/rank{rank:04d}.json') for _,_,rank in children],extra_warmup_G5_calls=workers*2)
    save(logs/'COMPLETE.json',value)
    print('B21_FEEDBACK_POOL_COMPLETE',a.scope,total,elapsed,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--library',required=True);p.add_argument('--physical',required=True);p.add_argument('--scope',default='formal');p.add_argument('--processes',type=int,default=0)
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=16);p.add_argument('--dsw',action='store_true');p.add_argument('--panel-scenes',type=int,default=6);main(p.parse_args())
