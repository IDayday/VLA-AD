"""One shared cold raw-input prefix, checkpointed packed files, no repeated VLM per expert."""
from b21_common_v1 import *
import argparse,subprocess,resource

def worker(a):
    from b21_native_setup_v1 import native_setup,core_config
    native_setup('raw_prefix/'+a.scope+'/'+str(a.shard)+'/'+str(a.rank))
    import torch,numpy as np
    from b21_raw_prefix_v3 import Cases,Extractor
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.device_count()==1
    data=read(NV/'resources/DATA.json');ids=sorted(data['indices']['TRAIN']+data['indices']['TUNE'])
    if a.scope in ['DSW','real16']:ids=sorted(data['indices']['TRAIN'][:4 if a.scope=='DSW' else 32]+data['indices']['TUNE'][:4 if a.scope=='DSW' else 32])
    ids=ids[a.shard::a.shards][a.rank::a.world]
    dest=ROOT/('shared_prefix/raw_v2' if a.scope=='formal' else 'engineering/minimal_prefix_'+a.scope+'_v1')/f'shard{a.shard:03d}/rank{a.rank:03d}'
    if (dest/'COMPLETE.json').exists():return
    dest.mkdir(parents=True,exist_ok=True);shape={'z':(len(ids),2800,384),'mask':(len(ids),2800),'aux':(len(ids),24),
        'scene':(len(ids),16,256),'ego':(len(ids),1,256),'trajectories':(len(ids),1,8,3)}
    files={}
    for name,s in shape.items():
        path=dest/(name+'.npy');dtype=np.bool_ if name=='mask' else np.float32
        files[name]=np.lib.format.open_memmap(path,mode='r+' if path.exists() else 'w+',dtype=dtype,shape=s)
    marks=dest/'COMMITTED.json';done=read(marks)['indices'] if marks.exists() else []
    assert done==ids[:len(done)]
    cases=Cases();model=Extractor();begin=time.perf_counter();cpu=time.process_time();counts=dict(images=0,VLM_calls=0,DrivoR_front_visual_calls=0,Base_G5_calls=0)
    trace=[];train_ids=set(data['indices']['TRAIN'])
    for offset,index in enumerate(ids):
        if offset<len(done):continue
        noises=1 if index in train_ids else 0
        out,cost=model.one(cases.one(index),base_noises=noises)
        for key,value in out.items():
            if key=='trajectories' and not noises:files[key][offset]=np.nan
            else:files[key][offset]=value
        # Flush a bounded chunk before marking it committed; a crash can only redo its tail.
        done.append(index);trace.append(dict(index=index,**cost))
        counts['images']+=1;counts['VLM_calls']+=1;counts['DrivoR_front_visual_calls']+=1;counts['Base_G5_calls']+=noises
        if len(done)%8==0 or len(done)==len(ids):
            for f in files.values():f.flush()
            save(marks,dict(time=stamp(),indices=done),replace=True)
            save(dest/'LIVE.json',dict(time=stamp(),done=len(done),total=len(ids),counts_current_attempt=counts,seconds=time.perf_counter()-begin),replace=True)
            # Global progress is emitted by the parent, never by concurrent ranks.
    for f in files.values():f.flush()
    save(dest/'COMPLETE.json',dict(status='COMPLETE_B21_RAW_PREFIX_RANK',time=stamp(),indices=ids,shape={k:list(v) for k,v in shape.items()},
        files={k:str(dest/(k+'.npy')) for k in files},raw_current_front=True,native_IL_and_Nav1_only=True,
        seconds=time.perf_counter()-begin,CPU_seconds=time.process_time()-cpu,
        child_CPU_seconds=resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime+resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime,
        peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,peak_GPU_bytes=torch.cuda.max_memory_allocated(),
        counts_current_attempt=counts,trace=trace,world=a.world,physical_device=os.getenv('B21_PHYSICAL_DEVICE','DSW')))
    print('B21_RAW_PREFIX_RANK_COMPLETE',a.scope,a.shard,a.rank,len(ids),flush=True)

def pool(a):
    devices=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    if a.scope!='DSW':assert len(devices)==16 and len(set(devices))==16
    else:assert len(devices)==1
    n=len(devices)*a.processes;dest=ROOT/'resources/prefix_pool_logs_v2'/a.scope/f'shard{a.shard:03d}'
    dest.mkdir(parents=True,exist_ok=False);children=[];begin=time.perf_counter()
    for rank in range(n):
        log=(dest/f'rank{rank:03d}.log').open('x');device=devices[rank%len(devices)]
        p=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--scope',a.scope,'--shard',str(a.shard),
            '--shards',str(a.shards),'--rank',str(rank),'--world',str(n)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,B21_PHYSICAL_DEVICE=device),stdout=log,stderr=subprocess.STDOUT)
        children.append((p,log,rank))
    from b21_parent_progress_v2 import monitor
    data=read(NV/'resources/DATA.json');ids=sorted(data['indices']['TRAIN']+data['indices']['TUNE'])
    if a.scope in ['DSW','real16']:ids=sorted(data['indices']['TRAIN'][:4 if a.scope=='DSW' else 32]+data['indices']['TUNE'][:4 if a.scope=='DSW' else 32])
    total=len(ids[a.shard::a.shards])
    base=ROOT/('shared_prefix/raw_v2' if a.scope=='formal' else 'engineering/minimal_prefix_'+a.scope+'_v1')/f'shard{a.shard:03d}'
    monitor(children,base,total,'raw_prefix')
    errors=[]
    for p,log,rank in children:
        rc=p.wait();log.close()
        if rc:errors.append(dict(rank=rank,exit_code=rc))
    assert not errors,errors
    save(dest/'COMPLETE.json',dict(status='COMPLETE_B21_RAW_PREFIX_POOL',time=stamp(),processes=n,devices=devices,seconds=time.perf_counter()-begin,shard=a.shard,shards=a.shards))

def merge(a):
    import numpy as np
    data=read(NV/'resources/DATA.json');source=ROOT/'shared_prefix/raw_v2';mapping=np.full((len(data['rows']),2),-1,np.int64);paths=[];proofs=[]
    for shard in range(a.shards):
        for rank in range(16*a.processes):
            folder=source/f'shard{shard:03d}/rank{rank:03d}';proof=read(folder/'COMPLETE.json');assert proof['status']=='COMPLETE_B21_RAW_PREFIX_RANK'
            slot=len(paths);ids=proof['indices'];assert np.all(mapping[ids]==-1)
            mapping[ids,0]=slot;mapping[ids,1]=np.arange(len(ids));paths.append(str(folder));proofs.append(ref(folder/'COMPLETE.json'))
    expected=sorted(data['indices']['TRAIN']+data['indices']['TUNE']);assert np.flatnonzero(mapping[:,0]>=0).tolist()==expected
    dest=source/'MAPPING.npy';assert not dest.exists();np.save(dest,mapping)
    save(source/'COMPLETE.json',dict(status='PASS_B21_RAW_TRAIN_TUNE_PREFIX_COMPLETE',time=stamp(),mapping=str(dest),shards=paths,
        rank_manifests=proofs,indices=expected,TRAIN=85813,TUNE=17475,TEST_not_generated_before_selection=True,
        actual_recomputed_raw_input_prefix=True,Base_G5_TRAIN_single_S0=True,TUNE_has_no_Base_G_calls=True,TUNE_trajectory_slots_intentionally_NaN=True,only_published_pretrained_weights=True))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['worker','pool','merge']);p.add_argument('--scope',default='DSW');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=1)
    p.add_argument('--processes',type=int,default=2);p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1);a=p.parse_args();globals()[a.action](a)
