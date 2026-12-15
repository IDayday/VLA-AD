"""Frozen own A E4 -> candidate summaries; TRAIN/TUNE only before F selection."""
from b21_native_setup_v1 import *
import argparse,subprocess,resource


def destination(cfg,a):
    return Path(cfg['workflow_root'])/'predictions'/cfg['name']/a.population


def ids_for(a):
    import numpy as np
    meta=read(NV/'resources/DATA.json')
    if a.population=='TRAIN_TUNE':ids=np.sort(np.asarray(meta['indices']['TRAIN']+meta['indices']['TUNE'],np.int64))
    else:ids=np.asarray(meta['indices']['TEST'],np.int64)
    return ids[:a.limit] if a.limit else ids


def worker(a):
    native_setup('A_prediction/'+a.population+'/'+str(a.rank))
    import torch,numpy as np
    from b13_v1_core import Data,make_model
    from concurrent.futures import ThreadPoolExecutor
    torch.set_num_threads(1);torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    cfg=read(a.config);start=time.perf_counter();cpu=time.process_time();data=Data(cfg)
    if a.conditions:
        proof=read(a.conditions);data.mapping=np.load(proof['mapping'],mmap_mode='r');data.paths=proof['shards'];data.opened.clear()
    root=destination(cfg,a);path=Path(a.weights) if a.weights else Path(cfg['workflow_root'])/'runs'/cfg['name']/'formal/epoch4/weights.pt'
    if not a.engineering:
        assert path.resolve().is_relative_to(ROOT/cfg['name'].removeprefix('B21_'))
        if a.population=='TEST':
            assert read(Path(cfg['workflow_root'])/'F_FROZEN_SELECTION.json')['uses_TEST'] is False
        assert a.limit==0
    model=make_model(cfg).cuda().eval();model.set_calls(3)
    model.bridge.load_state_dict(torch.load(path,map_location='cuda',weights_only=False)['bridge'],strict=True)
    model.requires_grad_(False);ids=ids_for(a);chunks=[ids[j:j+2] for j in range(0,len(ids),2)][a.rank::a.world]
    arrays=[];selected=[];read_wall=0.;read_CPU=0.;read_count=0
    def fetch(indices):
        nonlocal read_wall,read_CPU,read_count
        wall=time.perf_counter();c=time.process_time();result={k:v.pin_memory() for k,v in data.batch(indices).items() if k!='target'}
        read_wall+=time.perf_counter()-wall;read_CPU+=time.process_time()-c;read_count+=len(indices)
        return result
    folder=root/'workers'/f'rank{a.rank:04d}';folder.mkdir(parents=True,exist_ok=False)
    if a.engineering:
        with torch.inference_mode():
            warm={k:v.cuda(non_blocking=True) for k,v in fetch(chunks[0]).items()};model(warm);model(warm)
        torch.cuda.synchronize();save(root/'ready'/f'rank{a.rank:04d}.json',dict(time=stamp(),ready=True))
        while not Path(a.go).exists():time.sleep(.05)
    torch.cuda.synchronize();steady=time.perf_counter()
    with torch.inference_mode(),ThreadPoolExecutor(1) as loader:
        pending=loader.submit(fetch,chunks[0]) if chunks else None
        for step,ii in enumerate(chunks):
            batch=pending.result()
            if step+1<len(chunks):pending=loader.submit(fetch,chunks[step+1])
            output=model({k:v.cuda(non_blocking=True) for k,v in batch.items()})['trajectory']
            arrays.append(output.cpu().numpy());selected.extend(map(int,ii))
            if step%32==0:save(folder/'LIVE.json',dict(time=stamp(),done=len(selected),total=sum(len(i) for i in chunks)),replace=True)
    torch.cuda.synchronize();values=np.concatenate(arrays) if arrays else np.empty((0,33,8,3),np.float32)
    assert values.shape==(len(selected),33,8,3) and np.isfinite(values).all()
    from b21_pair_worker_v1 import artifact
    result=artifact(folder/'PREDICTED.npz',indices=np.asarray(selected,np.int64),trajectories=values)
    save(folder/'COMPLETE.json',dict(status='COMPLETE_B21_A_ONLY_CANDIDATE_SUMMARY_RANK',time=stamp(),rank=a.rank,world=a.world,
        scenes=len(selected),population=a.population,result=result,weights=ref(path),auxiliary_calls=len(selected)*33*3,
        wall_seconds=time.perf_counter()-start,steady_wall_seconds=time.perf_counter()-steady,
        CPU_seconds=time.process_time()-cpu,peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        input_read_wall_seconds=read_wall,input_read_CPU_seconds=read_CPU,input_scenes_read=read_count,
        engineering_only=a.engineering,original_G_not_executed=True,one_frozen_model_per_inference_process=True))


def pool(a):
    devices=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',');assert len(devices)==(1 if a.engineering and a.dsw else 16)
    cfg=read(a.config);root=destination(cfg,a);ids=ids_for(a);workers=len(devices)*a.processes
    assert len(ids)>=workers*2
    if a.engineering:assert a.limit and a.population.startswith('panel_') is False
    if a.tag:root=root.parent/(a.population+'_'+a.tag)
    # Per-run population tag is passed as a physical output override, not a new data split.
    logs=root/'launch';logs.mkdir(parents=True,exist_ok=False);children=[];start=time.perf_counter();go=logs/'GO.json'
    for rank,device in enumerate(devices*a.processes):
        log=(logs/f'rank{rank:04d}.log').open('x')
        cmd=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--config',a.config,'--population',a.population,
            '--rank',str(rank),'--world',str(workers),'--limit',str(a.limit),'--go',str(go),'--tag',a.tag]
        if a.weights:cmd+=['--weights',a.weights]
        if a.conditions:cmd+=['--conditions',a.conditions]
        if a.engineering:cmd+=['--engineering']
        children.append((subprocess.Popen(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=device),stdout=log,stderr=subprocess.STDOUT),log,rank))
    if a.engineering:
        import torch
        free,total=torch.cuda.mem_get_info();peak=total-free
    steady=None;last=-1
    while any(child.poll() is None for child,_,_ in children):
        if a.engineering:
            ready=list((root/'ready').glob('rank*.json'))
            if steady is None and (len(ready)==workers or any(child.poll() not in [None,0] for child,_,_ in children)):
                steady=time.perf_counter();save(go,dict(time=stamp(),ready=len(ready),workers=workers))
            free,total=torch.cuda.mem_get_info();peak=max(peak,total-free)
        done=0
        for _,_,rank in children:
            folder=root/'workers'/f'rank{rank:04d}'
            if (folder/'COMPLETE.json').exists():done+=read(folder/'COMPLETE.json')['scenes']
            elif (folder/'LIVE.json').exists():done+=read(folder/'LIVE.json')['done']
        if done>last:progress(done,len(ids),'B21_A_summaries_'+a.population+'_'+a.tag);last=done
        time.sleep(.5 if a.engineering else 10)
    errors=[]
    for child,log,rank in children:
        rc=child.wait();log.close()
        if rc:errors.append(dict(rank=rank,exit_code=rc))
    assert not errors,errors
    rows=[read(root/'workers'/f'rank{rank:04d}/COMPLETE.json') for rank in range(workers)]
    import numpy as np
    packs=[np.load(row['result']['path']) for row in rows];indices=np.concatenate([p['indices'] for p in packs]);values=np.concatenate([p['trajectories'] for p in packs])
    order=np.argsort(indices);indices=indices[order];values=values[order];assert np.array_equal(indices,ids)
    from b21_pair_worker_v1 import artifact
    result=artifact(root/'PREDICTED.npz',indices=indices,trajectories=values);wall=time.perf_counter()-start
    proof=dict(status='PASS_B21_OWN_A_ONLY_CANDIDATE_SUMMARIES',time=stamp(),scenes=len(ids),population=a.population,
        result=result,devices=len(devices),world=workers,processes_per_GPU=a.processes,engineering_only=a.engineering,
        weights=rows[0]['weights'],original_G_not_executed=True,wall_seconds=wall,allocated_GPU_hours=wall*len(devices)/3600,
        CPU_seconds=sum(r['CPU_seconds'] for r in rows),calls=len(ids)*33*3,
        rank_costs=[ref(root/'workers'/f'rank{rank:04d}/COMPLETE.json') for rank in range(workers)])
    if a.engineering:proof.update(steady_wall_seconds=time.perf_counter()-steady,steady_scenes_per_second=len(ids)/(time.perf_counter()-steady),device0_sampled_peak_used_bytes=peak)
    save(root/'COMPLETE.json',proof);print('B21_A_SUMMARIES_READY',a.population,a.tag,len(ids),flush=True)


def main(a):
    if a.tag:
        global destination
        original=destination
        def destination(cfg,args):
            path=original(cfg,args);return path.parent/(args.population+'_'+args.tag)
    (worker if a.action=='worker' else pool)(a)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['worker','pool']);p.add_argument('--config',required=True)
    p.add_argument('--population',choices=['TRAIN_TUNE','TEST'],default='TRAIN_TUNE');p.add_argument('--weights',default='');p.add_argument('--conditions',default='')
    p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=1);p.add_argument('--processes',type=int,default=2)
    p.add_argument('--limit',type=int,default=0);p.add_argument('--go',default='');p.add_argument('--tag',default='');p.add_argument('--engineering',action='store_true');p.add_argument('--dsw',action='store_true');main(p.parse_args())
