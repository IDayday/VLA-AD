"""TEST raw images only after one actual F freeze; shared by both frozen models."""
from b21_native_setup_v1 import *
import argparse,subprocess,resource


def ids_for(a):
    import numpy as np
    meta=read(NV/'resources/DATA.json');population='TUNE' if a.engineering else 'TEST'
    ids=np.asarray(meta['indices'][population],np.int64)
    return ids[:a.limit] if a.limit else ids


def worker(a):
    native_setup('final_raw_prefix/'+str(a.rank))
    import numpy as np,torch
    from b21_raw_prefix_v3 import Cases,Extractor
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    ids=ids_for(a)[a.rank::a.world];root=Path(a.output)/f'workers/rank{a.rank:03d}'
    root.mkdir(parents=True,exist_ok=False);start=time.perf_counter();cpu=time.process_time()
    shape=dict(z=(len(ids),2800,384),mask=(len(ids),2800),aux=(len(ids),24),scene=(len(ids),16,256),ego=(len(ids),1,256))
    arrays={key:np.lib.format.open_memmap(root/(key+'.npy'),mode='w+',dtype=np.bool_ if key=='mask' else np.float32,shape=value) for key,value in shape.items()}
    cases=Cases();extractor=Extractor();records=[]
    for position,index in enumerate(ids):
        value,cost=extractor.one(cases.one(int(index)),base_noises=0)
        for key,target in arrays.items():target[position]=value[key]
        records.append(dict(index=int(index),**cost))
        if (position+1)%8==0 or position+1==len(ids):
            for array in arrays.values():array.flush()
            save(root/'COMMITTED.json',dict(time=stamp(),indices=ids[:position+1].tolist()),replace=True)
            save(root/'LIVE.json',dict(time=stamp(),done=position+1,total=len(ids)),replace=True)
    save(root/'COMPLETE.json',dict(status='COMPLETE_B21_FINAL_RAW_PREFIX_RANK',time=stamp(),indices=ids.tolist(),
        root=str(root),scenes=len(ids),trace=records,Base_G5_calls=0,original_raw_front_only=True,
        only_original_IL_and_Nav1_visual_weights=True,no_learned_A_or_F_read=True,
        cost=dict(wall_seconds=time.perf_counter()-start,CPU_seconds=time.process_time()-cpu,
            peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),
            peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))


def pool(a):
    import numpy as np
    if not a.engineering:
        gates=[ROOT/'REPAIR_S0/workflow_v1/F_FROZEN_SELECTION.json']
        assert read(ROOT/'BUDGET_REFERENCE_S0_V1.json')['no_TEST_read'] is True
        verified=[read(p) for p in gates if p.exists()];assert verified and any(p['all_curves_complete'] and p['uses_TEST'] is False for p in verified)
        assert not a.limit
    devices=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',');assert len(devices)==(1 if a.dsw else 16)
    ids=ids_for(a);world=len(devices)*a.processes;assert len(ids)>=world
    output=Path(a.output).resolve();assert output.is_relative_to(ROOT)
    logs=output/'launch';logs.mkdir(parents=True,exist_ok=False);children=[];start=time.perf_counter()
    for rank,device in enumerate(devices*a.processes):
        log=(logs/f'rank{rank:03d}.log').open('x')
        cmd=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--output',str(output),
            '--rank',str(rank),'--world',str(world),'--limit',str(a.limit)]
        if a.engineering:cmd+=['--engineering']
        children.append((subprocess.Popen(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=device),stdout=log,stderr=subprocess.STDOUT),log,rank))
    last=-1
    while any(child.poll() is None for child,_,_ in children):
        done=0
        for _,_,rank in children:
            folder=output/f'workers/rank{rank:03d}'
            if (folder/'COMPLETE.json').exists():done+=read(folder/'COMPLETE.json')['scenes']
            elif (folder/'LIVE.json').exists():done+=read(folder/'LIVE.json')['done']
        if done>last:progress(done,len(ids),'B21_final_raw_front_prefix');last=done
        time.sleep(2 if a.engineering else 10)
    errors=[]
    for child,log,rank in children:
        rc=child.wait();log.close()
        if rc:errors.append(dict(rank=rank,exit_code=rc))
    assert not errors,errors
    meta=read(NV/'resources/DATA.json');count=len(meta['rows']);mapping=np.full((count,2),-1,np.int64)
    scene=np.lib.format.open_memmap(output/'scene.npy',mode='w+',dtype=np.float32,shape=(count,16,256));scene[:]=np.nan
    ego=np.lib.format.open_memmap(output/'ego.npy',mode='w+',dtype=np.float32,shape=(count,1,256));ego[:]=np.nan
    paths=[];receipts=[]
    for rank in range(world):
        folder=output/f'workers/rank{rank:03d}';proof=read(folder/'COMPLETE.json');ix=proof['indices'];assert np.all(mapping[ix]==-1)
        mapping[ix,0]=rank;mapping[ix,1]=np.arange(len(ix));paths.append(str(folder));receipts.append(proof)
        scene[ix]=np.load(folder/'scene.npy',mmap_mode='r');ego[ix]=np.load(folder/'ego.npy',mmap_mode='r')
    assert np.array_equal(np.flatnonzero(mapping[:,0]>=0),np.sort(ids));scene.flush();ego.flush();np.save(output/'mapping.npy',mapping)
    elapsed=time.perf_counter()-start
    save(output/'COMPLETE.json',dict(status='PASS_B21_FINAL_RAW_IMAGES_PREFIX',time=stamp(),scenes=len(ids),
        population='TUNE_ENGINEERING' if a.engineering else 'TEST',mapping=str(output/'mapping.npy'),shards=paths,
        scene=str(output/'scene.npy'),ego=str(output/'ego.npy'),Base_G5_calls=0,raw_images=True,engineering_only=a.engineering,
        no_TEST_score_or_teacher_used=True,shared_once_between_both_groups=True,
        cost=dict(wall_seconds=elapsed,allocated_GPU_hours=len(devices)*elapsed/3600,
            CPU_seconds=sum(p['cost']['CPU_seconds'] for p in receipts),devices=len(devices),raw_images=len(ids),
            peak_GPU_allocated_bytes=max(p['cost']['peak_GPU_allocated_bytes'] for p in receipts))))
    print('B21_FINAL_RAW_IMAGES_PREFIX_READY',len(ids),a.engineering,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['worker','pool']);p.add_argument('--output',required=True)
    p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=1);p.add_argument('--processes',type=int,default=4)
    p.add_argument('--limit',type=int,default=0);p.add_argument('--engineering',action='store_true');p.add_argument('--dsw',action='store_true')
    a=p.parse_args();(worker if a.action=='worker' else pool)(a)
