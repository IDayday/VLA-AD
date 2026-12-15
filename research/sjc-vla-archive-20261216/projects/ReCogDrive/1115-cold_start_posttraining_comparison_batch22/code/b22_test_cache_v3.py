"""Terminal-only TEST image conditions, never scores or training/mining targets."""
from b22_common_v1 import *
import argparse,concurrent.futures,resource,subprocess


def frozen_selection(group):
    folder=ROOT/'selection'/group
    source=folder/'BUDGET_REPRESENTATIVE_V1.json'
    if source.exists():
        d=read(source)
        assert d['status']=='FROZEN_B22_BUDGET_TUNE_REPRESENTATIVE' and not d['TEST_used']
        q=read(d['qualification']['path'])
        assert not q['read_TUNE_scores'] and not q['read_TEST_scores']
        assert q['first_over_update'] is not None or (folder/'FINAL_SELECTION_V1.json').exists()
        return source
    source=folder/'FINAL_SELECTION_V1.json';d=read(source)
    assert d['status']=='FROZEN_B22_BUDGET_AND_SUFFICIENT_REPRESENTATIVES'
    assert d['all_prescribed_full_TUNE_accepted'] and not d['TEST_used_for_selection']
    return source

def worker(a):
    setup(f'raw_TEST/{a.group}/{a.scope}/{a.rank}')
    import torch,numpy as np
    from b22_original_v3 import OriginalData,Extractor
    torch.cuda.set_device(0);torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    data=OriginalData();allids=data.meta['indices']['TEST']
    if a.scope.startswith('DSW'):allids=allids[:2]
    selection=frozen_selection(a.group) if not a.scope.startswith('DSW') else None
    ids=allids[a.rank::a.world];folder=ROOT/'cold_start'/a.group/a.scope/f'rank{a.rank:03d}'
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'COMPLETE.json').exists():
        d=read(folder/'COMPLETE.json');assert d['indices']==ids and d['world']==a.world
        return
    prior=read(folder/'COMMITTED.json') if (folder/'COMMITTED.json').exists() else dict(rows=0,indices_prefix=[])
    start=prior['rows'];assert prior['indices_prefix']==ids[:start]

    arrays={k:np.lib.format.open_memmap(folder/(k+'.npy'),mode='r+' if (folder/(k+'.npy')).exists() else 'w+',dtype=dtype,shape=(len(ids),*shape))
            for k,shape,dtype in [('z',(2800,384),np.float32),('mask',(2800,),np.bool_),('aux',(24,),np.float32)]}
    model=Extractor();begin=time.monotonic();cpu=time.process_time();costs=[]
    task=os.getenv('COMPUTE_POOL_TASK','DSW_'+str(os.getpid()))
    calls=(folder/(task+'_RAW_CALLS.jsonl')).open('a',buffering=1)

    def fetch(i):return data.one(i,GT=False)
    with concurrent.futures.ThreadPoolExecutor(1) as loader:
        pending=loader.submit(fetch,ids[start]) if start<len(ids) else None
        for j in range(start,len(ids)):
            i=ids[j]
            row,case,gt=pending.result();assert row['population']=='TEST' and gt is None
            if j+1<len(ids):pending=loader.submit(fetch,ids[j+1])
            value,base,cost=model.one(case,base=False);assert base is None and cost['Base_G5_calls']==0
            for k in arrays:arrays[k][j]=value[k]
            record=dict(index=i,pixel_shape=cost['pixel_shape'],seconds=cost['wall_seconds'],CPU_seconds=cost['CPU_seconds'])
            costs.append(record);calls.write(json.dumps(record)+'\n')
            if (j+1)%16==0 or j+1==len(ids):
                for value in arrays.values():value.flush()
                save(folder/'COMMITTED.json',dict(time=stamp(),rows=j+1,indices_prefix=ids[:j+1]),replace=True)
                save(folder/'LIVE.json',dict(time=stamp(),done=j+1,total=len(ids)),replace=True)
    for value in arrays.values():value.flush()
    calls.close()
    save(folder/'COMPLETE.json',dict(status='COMPLETE_B22_RAW_TEST_CONDITIONS_RANK',time=stamp(),group=a.group,scope=a.scope,
        rank=a.rank,world=a.world,indices=ids,physical_device=os.getenv('B22_PHYSICAL_DEVICE'),scenes=len(ids),
        arrays={k:str(folder/(k+'.npy')) for k in arrays},raw_case_records=costs,
        resumed_committed_rows=start,all_actual_call_logs=[str(p) for p in sorted(folder.glob('*_RAW_CALLS.jsonl'))],
        selection_freeze=ref(selection) if not a.scope.startswith('DSW') else None,
        no_GT_Base_scores_hard_labels_or_updated_policy_predictions=True,wall_seconds=time.monotonic()-begin,CPU_seconds=time.process_time()-cpu,
        peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
        charge='engineering' if a.scope.startswith('DSW') else 'terminal_evaluation_not_training_budget'))

def pool(a):
    import numpy as np
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16
    concurrency=read(ROOT/'acceptance/COLD_CONCURRENCY_DSW_V1.json')['selected_processes'];world=16*concurrency
    task=os.environ.get('COMPUTE_POOL_TASK',str(os.getpid()));logs=ROOT/'resources/test_cache_launches'/a.group/task;logs.mkdir(parents=True,exist_ok=False)
    children=[];begin=time.monotonic()
    try:
        for r in range(world):
            device=devices[r%16];f=(logs/f'rank{r:03d}.log').open('x')
            cmd=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--group',a.group,'--scope',a.scope,'--rank',str(r),'--world',str(world)]
            children.append((subprocess.Popen(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,B22_PHYSICAL_DEVICE=device),stdout=f,stderr=subprocess.STDOUT),f))
        while any(p.poll() is None for p,_ in children):
            failed=[p.returncode for p,_ in children if p.poll() not in [None,0]]
            if failed:raise RuntimeError(failed)
            done=0
            for r in range(world):
                p=ROOT/'cold_start'/a.group/a.scope/f'rank{r:03d}/LIVE.json'
                if p.exists():done+=read(p)['done']
            progress(done,12146,'b22_raw_TEST_'+a.group);time.sleep(15)
        rows=[read(ROOT/'cold_start'/a.group/a.scope/f'rank{r:03d}/COMPLETE.json') for r in range(world)]
        assert len({r['physical_device'] for r in rows})==16
        indices=[i for row in rows for i in row['indices']];assert len(indices)==len(set(indices))==12146
        mapping=np.full((115434,2),-1,np.int64)
        for r,row in enumerate(rows):
            for j,i in enumerate(row['indices']):mapping[i]=r,j
        path=ROOT/'cold_start'/a.group/a.scope/'mapping.npy'
        if path.exists():assert np.array_equal(np.load(path),mapping)
        else:
            with path.open('xb') as f:np.save(f,mapping)
        save(path.parent/'COMPLETE.json',dict(status='COMPLETE_B22_INDEPENDENT_RAW_TEST_CACHE',time=stamp(),group=a.group,scenes=12146,
            world=world,rank_receipts=[str(path.parent/f'rank{r:03d}/COMPLETE.json') for r in range(world)],mapping=ref(path),
            wall_seconds=time.monotonic()-begin,terminal_only=True,no_testing_before_model_freeze=True,
            selection_freeze=ref(frozen_selection(a.group))) )
    finally:
        for p,_ in children:
            if p.poll() is None:p.terminate()
        for p,f in children:
            try:p.wait(timeout=60)
            except subprocess.TimeoutExpired:p.kill();p.wait()
            f.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['worker','pool']);p.add_argument('--group',required=True)
    p.add_argument('--scope',default='TEST_v2');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=1)
    a=p.parse_args();worker(a) if a.action=='worker' else pool(a)
