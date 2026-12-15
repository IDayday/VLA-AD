"""User-requested dedicated resource filling; never a scientific model cost."""
from b21_common_v1 import *
import argparse,subprocess,resource,math,socket

JOB='dlcsll4i3gopzrpb';NODE=JOB+'-master-0'
BASE=ROOT/'infrastructure/dedicated_fill8_v1'


def worker(a):
    import torch
    torch.set_num_threads(1);torch.cuda.set_device(0)
    assert torch.cuda.device_count()==1
    if not a.smoke:assert socket.gethostname()==NODE
    start=time.perf_counter();cpu=time.process_time();n=32768
    with torch.inference_mode():
        x=torch.empty((n,n),device='cuda',dtype=torch.bfloat16).uniform_(-.02,.02)
        y=torch.empty_like(x).uniform_(-.02,.02);z=torch.empty_like(x)
        torch.mm(x,y,out=z);torch.cuda.synchronize()
        loops=0;last_write=0.;stop=time.time()+a.seconds if a.smoke else float(read(BASE/'CONFIG.json')['compute_stop_epoch'])
        while time.time()<stop and not (Path(a.run)/'STOP_WORKERS.json').exists():
            for _ in range(4):torch.mm(x,y,out=z)
            torch.cuda.synchronize();loops+=4
            if time.perf_counter()-last_write>=30:
                save(Path(a.run)/f'rank{a.rank:02d}_LIVE.json',dict(time=stamp(),iterations=loops,
                    seconds=time.perf_counter()-start,device=torch.cuda.get_device_name(0)),replace=True)
                last_write=time.perf_counter()
        sample=float(z[0,0]);assert math.isfinite(sample)
        result=dict(status='COMPLETE_USER_AUTHORIZED_NONRESEARCH_GPU_FILL',time=stamp(),rank=a.rank,
            device=torch.cuda.get_device_name(0),dimension=n,dtype='bfloat16',iterations=loops,
            actual_wall_seconds=time.perf_counter()-start,CPU_seconds=time.process_time()-cpu,
            peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),
            sample=sample,estimated_GEMM_FLOPs=loops*2*n**3,engineering_only=a.smoke,
            scientific_training=False,include_in_method_cost=False,no_large_disk_outputs=True)
        save(Path(a.run)/f'rank{a.rank:02d}_COMPLETE.json',result)
    print('DEDICATED_FILL_WORKER_COMPLETE',a.rank,loops,flush=True)


def pool(a):
    assert socket.gethostname()==NODE
    devices=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',');assert len(devices)==8 and len(set(devices))==8
    run=Path(a.run);run.mkdir(parents=True,exist_ok=False);cfg=read(BASE/'CONFIG.json')
    duration=max(1,int(cfg['compute_stop_epoch']-time.time()));start=time.perf_counter();children=[]
    for rank,device in enumerate(devices):
        log=(run/f'rank{rank:02d}.log').open('x')
        child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--run',str(run),'--rank',str(rank)],
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=device),stdout=log,stderr=subprocess.STDOUT)
        children.append((child,log,rank))
    while any(child.poll() is None for child,_,_ in children):
        failed=[rank for child,_,rank in children if child.poll() not in [None,0]]
        if failed and not (run/'STOP_WORKERS.json').exists():save(run/'STOP_WORKERS.json',dict(reason='sibling_failure',ranks=failed))
        progress(min(duration,int(time.perf_counter()-start)),duration,'dedicated_eight_GPU_user_fill_only')
        time.sleep(10)
    errors=[]
    for child,log,rank in children:
        rc=child.wait();log.close()
        if rc:errors.append(dict(rank=rank,exit_code=rc))
    assert not errors,errors
    rows=[read(run/f'rank{rank:02d}_COMPLETE.json') for rank in range(8)]
    save(run/'COMPLETE.json',dict(status='PASS_DEDICATED_EIGHT_GPU_FILL_WINDOW_FINISHED',time=stamp(),GPU_count=8,
        full_wall_seconds=time.perf_counter()-start,allocated_GPU_hours=8*(time.perf_counter()-start)/3600,
        worker_results=rows,only_user_dedicated_node_used=True,scientific_training=False,include_in_method_cost=False))
    print('DEDICATED_EIGHT_GPU_FILL_COMPLETE',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['pool','worker']);p.add_argument('--run',required=True)
    p.add_argument('--rank',type=int,default=0);p.add_argument('--smoke',action='store_true');p.add_argument('--seconds',type=float,default=20);a=p.parse_args()
    (worker if a.action=='worker' else pool)(a)
