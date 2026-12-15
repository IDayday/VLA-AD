"""Four independent cold caches, frozen original images/models only; node-local sixteen GPUs."""
from b22_common_v1 import *
import argparse,concurrent.futures,resource,socket,subprocess

def worker(a):
    setup(f'cold/{a.group}/{a.scope}/rank{a.rank:03d}')
    import numpy as np,torch
    from b22_original_v2 import OriginalData,Extractor
    torch.cuda.set_device(0);torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert a.group in GROUPS and torch.cuda.device_count()==1
    data=OriginalData();allids=sorted(data.meta['indices']['TRAIN']+data.meta['indices']['TUNE'])
    if a.scope=='real16':allids=allids[:128]
    elif a.scope.startswith('DSW'):allids=allids[:a.limit]
    ids=allids[a.rank::a.world];folder=ROOT/'cold_start'/a.group/a.scope/f'rank{a.rank:03d}'
    if (folder/'COMPLETE.json').exists():return
    folder.mkdir(parents=True,exist_ok=True);model=Extractor();begin=time.monotonic();cpu=time.process_time()
    arrays={}
    specs={'z':((len(ids),2800,384),np.float32),'mask':((len(ids),2800),np.bool_),'aux':((len(ids),24),np.float32)}
    if '-SFT-' in a.group:specs['GT']=((len(ids),8,3),np.float32)
    if a.group.endswith('BAL'):specs['Base_S0']=((len(ids),8,3),np.float32)
    cursor=read(folder/'COMMITTED.json')['rows'] if (folder/'COMMITTED.json').exists() else 0
    for key,(shape,dtype) in specs.items():
        path=folder/(key+'.npy');arrays[key]=np.lib.format.open_memmap(path,mode='r+' if path.exists() else 'w+',dtype=dtype,shape=shape)
        assert arrays[key].shape==shape and arrays[key].dtype==dtype
    rows=[]
    def fetch(i):
        return data.one(i,GT='GT' in arrays and data.meta['rows'][i]['population']=='TRAIN')
    with concurrent.futures.ThreadPoolExecutor(1) as loader:
        pending=loader.submit(fetch,ids[cursor]) if cursor<len(ids) else None
        for j in range(cursor,len(ids)):
            row,case,gt=pending.result()
            if j+1<len(ids):pending=loader.submit(fetch,ids[j+1])
            base=a.group.endswith('BAL') and row['population']=='TRAIN'
            out,plans,cost=model.one(case,base=base)
            for key in ['z','mask','aux']:arrays[key][j]=out[key]
            if 'GT' in arrays:arrays['GT'][j]=gt if gt is not None else np.zeros((8,3),np.float32)
            if 'Base_S0' in arrays:arrays['Base_S0'][j]=plans if plans is not None else np.zeros((8,3),np.float32)
            rows.append(dict(index=int(ids[j]),population=row['population'],pixel_shape=cost['pixel_shape'],seconds=cost['wall_seconds'],CPU_seconds=cost['CPU_seconds'],Base_G5_calls=cost['Base_G5_calls']))
            if (j+1)%16==0 or j+1==len(ids):
                for value in arrays.values():value.flush()
                save(folder/'COMMITTED.json',dict(time=stamp(),rows=j+1,indices_prefix=ids[:j+1],world=a.world,group=a.group),replace=True)
                save(folder/'LIVE.json',dict(time=stamp(),done=j+1,total=len(ids),seconds=time.monotonic()-begin),replace=True)
    for value in arrays.values():value.flush()
    save(folder/'COMPLETE.json',dict(status='COMPLETE_B22_OWN_RAW_COLD_PREFIX_RANK',time=stamp(),group=a.group,scope=a.scope,
        rank=a.rank,world=a.world,physical_device=os.getenv('B22_PHYSICAL_DEVICE'),indices=ids,scenes=len(ids),committed=len(ids),
        arrays={key:str(folder/(key+'.npy')) for key in arrays},fresh_original_inputs=True,no_historical_features_or_predictions=True,
        public_model=ref(ROOT/'manifests/ORIGINAL_MODELS_V1.json'),metadata=ref(ROOT/'manifests/DATA_V2.json'),
        Base_mining_only_BAL=a.group.endswith('BAL'),Base_S0_calls=sum(v['Base_G5_calls'] for v in rows),
        wall_seconds=time.monotonic()-begin,CPU_seconds=time.process_time()-cpu,peak_RSS_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,
        peak_GPU_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,peak_GPU_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
        raw_case_records=rows,cache_bytes=sum((folder/(key+'.npy')).stat().st_size for key in arrays),engineering_only=a.scope!='formal'))
    print('B22_COLD_RANK_COMPLETE',a.group,a.rank,len(ids),flush=True)

def pool(a):
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16
    assert a.processes in [2,3,4];world=16*a.processes;folder=ROOT/'resources/cold_launches'/a.group/a.scope
    folder.mkdir(parents=True,exist_ok=False);children=[];begin=time.monotonic()
    try:
        for rank in range(world):
            device=devices[rank%16];log=(folder/f'rank{rank:03d}.log').open('x')
            cmd=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--group',a.group,'--scope',a.scope,'--rank',str(rank),'--world',str(world),'--limit',str(a.limit)]
            children.append((subprocess.Popen(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,B22_PHYSICAL_DEVICE=device,PYTHONDONTWRITEBYTECODE='1'),stdout=log,stderr=subprocess.STDOUT),log,rank))
        while any(p.poll() is None for p,_,_ in children):
            failed=[(rank,p.returncode) for p,_,rank in children if p.poll() not in [None,0]]
            if failed:raise RuntimeError(failed)
            done=0;total=0
            for _,_,rank in children:
                base=ROOT/'cold_start'/a.group/a.scope/f'rank{rank:03d}';path=base/'COMPLETE.json' if (base/'COMPLETE.json').exists() else base/'LIVE.json'
                if path.exists():
                    d=read(path);done+=d.get('done',d.get('scenes',0));total+=d.get('total',d.get('scenes',0))
            progress(done,128 if a.scope=='real16' else 103288,'b22_cold_'+a.group+'_'+a.scope);time.sleep(15)
        assert all(p.returncode==0 for p,_,_ in children)
        rows=[read(ROOT/'cold_start'/a.group/a.scope/f'rank{rank:03d}/COMPLETE.json') for rank in range(world)]
        assert len({r['physical_device'] for r in rows})==16
        covered=[i for r in rows for i in r['indices']];assert len(set(covered))==len(covered)==(128 if a.scope=='real16' else 103288)
        mapping=np_mapping(rows)
        save(ROOT/'cold_start'/a.group/a.scope/'COMPLETE.json',dict(status='COMPLETE_B22_INDEPENDENT_COLD_CACHE',time=stamp(),group=a.group,world=world,
            scenes=len(covered),rank_receipts=[str(ROOT/'cold_start'/a.group/a.scope/f'rank{rank:03d}/COMPLETE.json') for rank in range(world)],mapping=mapping,
            wall_seconds=time.monotonic()-begin,allocated_GPU_hours=16*(time.monotonic()-begin)/3600,engineering_only=a.scope!='formal'))
    finally:
        for child,_,_ in children:
            if child.poll() is None:child.terminate()
        for child,log,_ in children:
            try:child.wait(timeout=60)
            except subprocess.TimeoutExpired:child.kill();child.wait()
            log.close()

def np_mapping(rows):
    import numpy as np
    mapping=np.full((115434,2),-1,np.int64)
    for rank,r in enumerate(rows):
        for offset,i in enumerate(r['indices']):assert mapping[i,0]==-1;mapping[i]=rank,offset
    folder=ROOT/'cold_start'/rows[0]['group']/rows[0]['scope'];path=folder/'mapping.npy'
    with path.open('xb') as f:np.save(f,mapping)
    return ref(path)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['worker','pool']);p.add_argument('--group',required=True);p.add_argument('--scope',default='formal');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=64);p.add_argument('--processes',type=int,default=4);p.add_argument('--limit',type=int,default=16);a=p.parse_args();worker(a) if a.action=='worker' else pool(a)
