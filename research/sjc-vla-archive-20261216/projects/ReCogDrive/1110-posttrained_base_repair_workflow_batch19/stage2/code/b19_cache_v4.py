"""Recalculate the chosen updated language model and retain exact FP32 post384.

Only the frozen language INPUT may be reused. No old final language token is
used as the new model output. Per-shard files have bounded checkpointing.
"""
from b19_common import *
import argparse,subprocess,concurrent.futures

def worker(a):
    setup('stage2/postcache/'+a.branch+'/'+a.scope+'/'+str(a.rank))
    import torch,numpy as np
    from b19_source_actor_v2 import load_source
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model,reader,chosen=load_source(a.branch)
    from b19_fast_inputs_v1 import FastInputs
    lightweight=FastInputs.__new__(FastInputs);lightweight.cases=reader.cases;reader=lightweight
    data=read(NV/'resources/DATA.json')
    ids=np.arange(115434) if a.scope=='formal' else np.array([x['global_index'] for x in read(branch_root(a.branch)/'pairs/CASES.json')['cases'][:64]])
    ids=ids[a.rank::a.world];root=branch_root(a.branch)/'input_cache_post/v1'/a.scope/f'rank{a.rank:03d}';root.mkdir(parents=True,exist_ok=True)
    source=ref(branch_root(a.branch)/'base/SOURCE_SELECTION_V1.json')
    if (root/'COMPLETE.json').exists():
        assert read(root/'COMPLETE.json')['source']==source;return
    if not (root/'indices.npy').exists():np.save(root/'indices.npy',ids)
    assert np.array_equal(np.load(root/'indices.npy'),ids)
    arrays={}
    for name,dtype,shape in [('z',np.float32,(len(ids),2800,384)),('mask',bool,(len(ids),2800)),('aux',np.float32,(len(ids),24))]:
        path=root/(name+'.npy');arrays[name]=np.lib.format.open_memmap(path,mode='r+' if path.exists() else 'w+',dtype=dtype,shape=shape)
    checkpoint=root/'CHECKPOINT.json';start=read(checkpoint)['completed'] if checkpoint.exists() else 0;began=time.monotonic()
    def one(index):
        row=dict(data['rows'][int(index)],domain='REAL',identity='REAL|'+data['rows'][int(index)]['token'])
        return reader.one(row)
    with torch.inference_mode(),concurrent.futures.ThreadPoolExecutor(1) as loader:
        future=loader.submit(one,ids[start]) if start<len(ids) else None
        for j in range(start,len(ids)):
            item=future.result()
            if j+1<len(ids):future=loader.submit(one,ids[j+1])
            hidden,_=model.hidden(item['features']);post=model.head.feature_encoder(hidden)[0]
            assert post.shape==(2800,384) and torch.isfinite(post).all()
            arrays['z'][j]=post.float().cpu().numpy();arrays['mask'][j]=item['mask'].numpy();arrays['aux'][j]=item['aux'].numpy()
            if (j+1)%8==0 or j+1==len(ids):
                for v in arrays.values():v.flush()
                save(checkpoint,dict(completed=j+1,total=len(ids),source=source),replace=True)
                save(root/'LIVE.json',dict(completed=j+1,total=len(ids),seconds=time.monotonic()-began,time=stamp()),replace=True)
    for v in arrays.values():v.flush()
    save(root/'COMPLETE.json',dict(status='COMPLETE_B19_OWN_PROJECTED_CACHE_SHARD',rank=a.rank,world=a.world,branch=a.branch,
        scenes=len(ids),indices=str(root/'indices.npy'),source=source,language_recomputed=True,old_final_language_outputs_reused=False,unused_old_IL_outputs_and_labels_not_read=True,
        stored_precision='float32',mask_aux_preserved=True,materialized_full_leaves=getattr(model,'_b19_materialized_full_leaves',0),device_name=torch.cuda.get_device_name(0),physical_device=os.environ.get('CUDA_VISIBLE_DEVICES'),peak_GiB=torch.cuda.max_memory_allocated()/2**30,seconds=time.monotonic()-began))

def pool(a):
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16
    workers=a.workers_per_gpu*16;assert a.workers_per_gpu in [1,2,4] and a.world%workers==0
    root=branch_root(a.branch)/'input_cache_post/v1'/a.scope/f'pool{a.pool:02d}';root.mkdir(parents=True,exist_ok=False)
    total=115434 if a.scope=='formal' else min(64,read(branch_root(a.branch)/'pairs/CASES.json')['scenes'])
    children=[]
    try:
        for local in range(workers):
            rank=a.pool*workers+local;log=(root/f'rank{rank:03d}.log').open('x')
            argv=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--branch',a.branch,'--scope',a.scope,'--rank',str(rank),'--world',str(a.world)]
            children.append((subprocess.Popen(argv,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[local%16])),log,rank))
        expected=sum(len(range(rank,total,a.world)) for _,_,rank in children)
        while any(p.poll() is None for p,_,_ in children):
            assert all(p.poll() in [None,0] for p,_,_ in children)
            done=0
            for _,_,rank in children:
                p=branch_root(a.branch)/'input_cache_post/v1'/a.scope/f'rank{rank:03d}/CHECKPOINT.json'
                if p.exists():done+=read(p)['completed']
            progress(done,expected,'b19_s2_post_'+a.branch+'_'+a.scope);time.sleep(15)
        assert all(p.returncode==0 for p,_,_ in children)
        save(root/'COMPLETE.json',dict(status='COMPLETE_B19_S2_LANGUAGE_POST_CACHE_POOL',branch=a.branch,scope=a.scope,
            scenes=expected,workers=workers,world=a.world,actual_GPUs=16,workers_per_GPU=a.workers_per_gpu))
    finally:
        for p,_,_ in children:
            if p.poll() is None:p.terminate()
        for p,log,_ in children:
            try:p.wait(timeout=30)
            except subprocess.TimeoutExpired:p.kill();p.wait()
            log.close()

def merge(a):
    import numpy as np
    total=115434 if a.scope=='formal' else min(64,read(branch_root(a.branch)/'pairs/CASES.json')['scenes'])
    mapping=np.full((115434,2),-1,np.int64);shards=[];indices=[]
    source=ref(branch_root(a.branch)/'base/SOURCE_SELECTION_V1.json');peak=0.
    for rank in range(a.world):
        root=branch_root(a.branch)/'input_cache_post/v1'/a.scope/f'rank{rank:03d}';d=read(root/'COMPLETE.json')
        assert d['source']==source and d['world']==a.world and d['language_recomputed']
        ids=np.load(root/'indices.npy');assert (mapping[ids,0]<0).all();mapping[ids,0]=rank;mapping[ids,1]=np.arange(len(ids));indices.extend(map(int,ids))
        z=np.load(root/'z.npy',mmap_mode='r');assert z.shape==(len(ids),2800,384) and z.dtype==np.float32
        if len(ids):assert np.isfinite(z[[0,-1]]).all()
        shards.append(str(root));peak=max(peak,d['peak_GiB'])
    assert len(indices)==len(set(indices))==total
    if a.scope=='formal':assert (mapping>=0).all()
    out=branch_root(a.branch)/'input_cache_post/v1';path=out/('mapping.npy' if a.scope=='formal' else 'real16_mapping.npy');assert not path.exists();np.save(path,mapping)
    save(out/('COMPLETE.json' if a.scope=='formal' else 'REAL16_GATE.json'),dict(status='COMPLETE_B19_OWN_POST384_CACHE' if a.scope=='formal' else 'PASS_B19_POST384_REAL16',
        scenes=total,shards=shards,mapping=str(path),source=ref(branch_root(a.branch)/'base/COMPLETE.json'),
        language_source=source,precision='float32',frozen_language_inputs_reused=True,new_language_output_recomputed=True,
        old_IL_post384_reused=False,peak_worker_GiB=peak))
    print('B19_S2_POST384_CACHE_ACCEPTED',a.branch,a.scope,total,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['worker','pool','merge']);p.add_argument('--branch',required=True,choices=BRANCHES)
    p.add_argument('--scope',default='formal');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=128)
    p.add_argument('--pool',type=int,default=0);p.add_argument('--workers-per-gpu',type=int,default=2);a=p.parse_args();globals()[a.action](a)
