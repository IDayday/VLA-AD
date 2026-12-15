"""Retained two updated projectors; read each frozen prefix once for both bases."""
from b19_common import *
import argparse, subprocess, concurrent.futures

def cache_root(branch): return branch_root(branch)/'input_cache_post/v1'

def projectors():
    import torch
    models={}
    for branch in BRANCHES:
        proof=read(branch_root(branch)/'base/PROJECTOR.json')
        assert ref(proof['weights']['path'])==proof['weights']
        m=torch.nn.Linear(1536,384)
        m.load_state_dict(torch.load(proof['weights']['path'],map_location='cpu',weights_only=True),strict=True)
        models[branch]=m.float().cuda().eval().requires_grad_(False)
    return models

def extract():
    setup('cache/extract')
    import torch
    for branch in BRANCHES:
        root=branch_root(branch)/'base'; source=read(root/'COMPLETE.json')['weights']
        assert ref(source['path'])==source
        state=torch.load(source['path'],map_location='cpu',weights_only=False)['state']
        weights={k.removeprefix('feature_encoder.'):v for k,v in state.items() if k.startswith('feature_encoder.')}
        target=root/'PROJECTOR.pt'; assert not target.exists()
        torch.save(weights,target)
        save(root/'PROJECTOR.json',dict(status='FROZEN_B19_OWN_UPDATED_PROJECTOR',weights=ref(target),native_source=source))
    print('B19_TWO_PROJECTORS_EXTRACTED',flush=True)

def smoke():
    import fcntl
    lock=(B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX)
    setup('cache/DSW')
    import torch,numpy as np
    from b19_model_v1 import Model,Reader
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    feature=projectors(); reader=Reader(); comparisons=[]
    for branch in BRANCHES:
        model=Model(branch)
        for case in read(branch_root(branch)/'pairs/CASES.json')['cases'][:2]:
            model.prepare(case);h,mask,aux,_,_=reader.one(case['global_index'])
            with torch.no_grad():z=feature[branch](h[None].cuda())
            err=float((z-model.z).abs().max());assert err==0
            assert np.array_equal(mask.numpy(),model.mask.cpu().numpy())
            assert np.array_equal(aux.numpy(),model.aux[0].cpu().numpy())
            comparisons.append(dict(branch=branch,index=case['global_index'],post384_error=err,mask_aux_equal=True))
        del model
        torch.cuda.empty_cache()
    save(ROOT/'resources/CACHE_DSW_GATE_V1.json',dict(status='PASS_B19_TWO_UPDATED_PROJECTOR_CACHES_DSW',
        comparisons=comparisons,pre1536_read_once_for_both_bases=True,precision='float32'))
    print('B19_CACHE_DSW_PASS',flush=True)

def worker(a):
    setup('cache/'+a.scope+'/'+str(a.rank))
    import torch,numpy as np
    from b19_model_v1 import Reader
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    assert torch.cuda.device_count()==1
    feature=projectors();reader=Reader()
    ids=np.arange(115434) if a.scope=='formal' else np.arange(32)
    ids=ids[a.rank::a.world];records={};starts=[]
    for branch in BRANCHES:
        root=cache_root(branch)/a.scope/f'rank{a.rank:03d}';root.mkdir(parents=True,exist_ok=True)
        if (root/'COMPLETE.json').exists():
            d=read(root/'COMPLETE.json');assert d['source']==ref(branch_root(branch)/'base/PROJECTOR.json')
            records[branch]=None;starts.append(len(ids));continue
        if not (root/'indices.npy').exists(): np.save(root/'indices.npy',ids)
        assert np.array_equal(np.load(root/'indices.npy'),ids)
        arrays={}
        for name,dtype,shape in [('z',np.float32,(len(ids),2800,384)),('mask',bool,(len(ids),2800)),('aux',np.float32,(len(ids),24))]:
            path=root/(name+'.npy')
            arrays[name]=np.lib.format.open_memmap(path,mode='r+' if path.exists() else 'w+',dtype=dtype,shape=shape)
        checkpoint=root/'CHECKPOINT.json';start=read(checkpoint)['completed'] if checkpoint.exists() else 0
        records[branch]=(root,arrays,start);starts.append(start)
    begin=time.monotonic()
    with torch.inference_mode(),concurrent.futures.ThreadPoolExecutor(1) as loader:
        start=min(starts)
        future=loader.submit(reader.one,int(ids[start])) if start<len(ids) else None
        for j in range(start,len(ids)):
            h,mask,aux,_,_=future.result()
            if j+1<len(ids):future=loader.submit(reader.one,int(ids[j+1]))
            gpu=h[None].cuda()
            for branch,item in records.items():
                if item is None or j<item[2]:continue
                root,arrays,_=item;z=feature[branch](gpu)[0]
                assert z.shape==(2800,384) and torch.isfinite(z).all()
                arrays['z'][j]=z.cpu().numpy();arrays['mask'][j]=mask.numpy();arrays['aux'][j]=aux.numpy()
            if (j+1)%16==0 or j+1==len(ids):
                for branch,item in records.items():
                    if item is None or j<item[2]:continue
                    root,arrays,_=item
                    for arr in arrays.values():arr.flush()
                    save(root/'CHECKPOINT.json',dict(completed=j+1,total=len(ids)),replace=True)
                    save(root/'LIVE.json',dict(completed=j+1,total=len(ids),seconds=time.monotonic()-begin),replace=True)
    for branch,item in records.items():
        if item is None:continue
        root,arrays,_=item
        for arr in arrays.values():arr.flush()
        save(root/'COMPLETE.json',dict(status='COMPLETE_B19_OWN_PROJECTED_CACHE_SHARD',rank=a.rank,world=a.world,
             branch=branch,scenes=len(ids),indices=str(root/'indices.npy'),source=ref(branch_root(branch)/'base/PROJECTOR.json'),
             input_precision='BF16 prefix interpreted exactly then FP32',stored_precision='float32',mask_aux_preserved=True))

def pool(a):
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16
    folder=ROOT/f'cache_joint/v1/{a.scope}/pool{a.pool:02d}';folder.mkdir(parents=True,exist_ok=False)
    children=[];total=115434 if a.scope=='formal' else 32
    try:
        for local,dev in enumerate(devices):
            rank=a.pool*16+local;log=(folder/f'rank{rank:03d}.log').open('x')
            argv=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--scope',a.scope,'--rank',str(rank),'--world',str(a.world)]
            children.append((subprocess.Popen(argv,env=dict(os.environ,CUDA_VISIBLE_DEVICES=dev),stdout=log,stderr=subprocess.STDOUT),log,rank))
        own_total=sum(len(range(rank,total,a.world)) for _,_,rank in children)
        while any(p.poll() is None for p,_,_ in children):
            assert all(p.poll() in [None,0] for p,_,_ in children)
            done=0
            for _,_,rank in children:
                path=cache_root(BRANCHES[0])/a.scope/f'rank{rank:03d}/CHECKPOINT.json'
                if path.exists():done+=read(path)['completed']
            progress(done,own_total,'b19_joint_post384_'+a.scope);time.sleep(10)
        assert all(p.returncode==0 for p,_,_ in children)
        save(folder/'COMPLETE.json',dict(status='COMPLETE_B19_TWO_UPDATED_CACHE_POOL',pool=a.pool,scope=a.scope,scenes=own_total))
    finally:
        for p,_,_ in children:
            if p.poll() is None:p.terminate()
        for p,f,_ in children:
            try:p.wait(timeout=30)
            except subprocess.TimeoutExpired:p.kill();p.wait()
            f.close()

def merge(a):
    import numpy as np
    total=115434 if a.scope=='formal' else 32
    for branch in BRANCHES:
        mapping=np.full((total,2),-1,np.int64);shards=[]
        for rank in range(a.world):
            root=cache_root(branch)/a.scope/f'rank{rank:03d}';d=read(root/'COMPLETE.json')
            assert d['world']==a.world and d['source']==ref(branch_root(branch)/'base/PROJECTOR.json')
            ids=np.load(root/'indices.npy');assert (mapping[ids,0]<0).all()
            mapping[ids,0]=rank;mapping[ids,1]=np.arange(len(ids));shards.append(str(root))
            z=np.load(root/'z.npy',mmap_mode='r');assert z.shape==(len(ids),2800,384) and z.dtype==np.float32
            # All rows checked finite during creation; independent boundary samples here.
            assert np.isfinite(z[[0,-1]]).all()
        assert (mapping>=0).all()
        path=cache_root(branch)/( 'mapping.npy' if a.scope=='formal' else 'real16_mapping.npy')
        assert not path.exists();np.save(path,mapping)
        dest=cache_root(branch)/( 'COMPLETE.json' if a.scope=='formal' else 'REAL16_GATE.json')
        save(dest,dict(status='COMPLETE_B19_OWN_POST384_CACHE' if a.scope=='formal' else 'PASS_B19_POST384_REAL16',
             scenes=total,shards=shards,mapping=str(path),source=ref(branch_root(branch)/'base/COMPLETE.json'),
             precision='float32',pre1536_cache_reused=True,old_IL_post384_reused=False))
    print('B19_TWO_UPDATED_CACHE_ACCEPTED',a.scope,total,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['extract','smoke','worker','pool','merge'])
    p.add_argument('--scope',default='formal');p.add_argument('--pool',type=int,default=0)
    p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=64)
    a=p.parse_args()
    if a.action in ['extract','smoke']:globals()[a.action]()
    else:globals()[a.action](a)
