"""Separate load/first-request diagnostics; never enters the steady timing table."""
from ic_common_v2 import *
import argparse,subprocess,socket

def worker(a):
    import torch,numpy as np
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_device(0);torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    begin=time.perf_counter();model,payload=runtime(a.route);torch.cuda.synchronize();loaded=time.perf_counter()
    initial_peak=torch.cuda.max_memory_allocated();resident=torch.cuda.memory_allocated()
    p=read(ROOT/'manifests/PROTOCOL.json');i=p['main_indices'][0];case=next(c for c in p['cases'] if c['index']==i)
    raw=payload(case)
    first=model.run(raw,variant=p['variants'][a.route]);second=model.run(raw,variant=p['variants'][a.route])
    z=np.load(p['reference_sources'][a.route]['reference']['path']);j=list(z['indices']).index(i)
    for value in [first,second]:
        assert value['choice']==int(z['choices'][j,0])
        assert float(abs(np.asarray(value['trajectory'])-z['trajectories'][j,0]).max())<2e-4
    values=getattr(model.proxy_cache,'projections',{}) if model.model is not None else {}
    projections=[dict(name=k,shape=list(v.shape),dtype=str(v.dtype),bytes=v.numel()*v.element_size(),
        fixed_linear_FLOPs=2*v.numel()*384) for k,v in values.items()]
    assert all(v['shape']==[33,384] and v['dtype']=='torch.float32' for v in projections)
    out=ROOT/'startup'/a.scope/f'card{a.rank:02}'/a.route
    save(out/'COMPLETE.json',dict(status='PASS_B21_S2_SEPARATE_LOAD_AND_FIRST_REQUEST_DIAGNOSTIC',time=stamp(),
        route=a.route,rank=a.rank,index=i,load_and_private_setup_wall_seconds=loaded-begin,
        initial_model_load_peak_allocated_bytes=initial_peak,loaded_model_resident_allocated_bytes=resident,
        first_request=first,following_request=second,constant_projection_matrices=projections,
        constant_projection_FLOPs=sum(v['fixed_linear_FLOPs'] for v in projections),
        constant_projection_bytes=sum(v['bytes'] for v in projections),
        physical_fixed_bias_CPU_setup_in_load_time_not_claimed_zero=True,
        first_minus_following_not_attributed_only_to_constant_projection=True,
        first_request_can_include_compilation_and_cache_warmup=True,
        not_part_of_formal_640_steady_requests_or_steady_peak_memory=True,
        filesystem_page_cache_not_reset=True,parameter_counts=model.parameter_counts,
        hardware=dict(device=torch.cuda.get_device_name(0),pod=socket.gethostname(),torch=torch.__version__,
            CPU_affinity=sorted(os.sched_getaffinity(0)))))
    model.pool.shutdown(wait=True)
    print('B21_S2_LOAD_AND_FIRST_REQUEST_DIAGNOSTIC',a.route,a.scope,loaded-begin,flush=True)

def launch(a):
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16
    cpus=sorted(os.sched_getaffinity(0));assert len(cpus)>=128
    folder=ROOT/'startup/formal/launcher';folder.mkdir(parents=True,exist_ok=False);jobs=[]
    try:
        for rank,device in enumerate(devices):
            route=ROUTES[rank%3];log=(folder/f'card{rank:02}.log').open('x');own=cpus[rank*8:(rank+1)*8]
            def pin(allowed=own):os.sched_setaffinity(0,allowed)
            jobs.append((subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--scope','formal',
                '--route',route,'--rank',str(rank)],preexec_fn=pin,stdout=log,stderr=subprocess.STDOUT,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,PYTHONDONTWRITEBYTECODE='1')),log,rank,route))
        for j,(child,log,rank,route) in enumerate(jobs):
            assert child.wait()==0,(rank,route);log.close();progress(j+1,16,'S2_load_first_request_diagnostic')
        save(ROOT/'startup/formal/COMPLETE.json',dict(status='PASS_B21_S2_FORMAL_LOAD_AND_CONSTANT_CACHE_DIAGNOSTIC',time=stamp(),
            sources=[ref(ROOT/'startup/formal'/f'card{rank:02}'/route/'COMPLETE.json') for _,_,rank,route in jobs],
            assignments='route=card modulo3; main startup card1, Base card0, Base33 card2; all retained',
            no_new_variant_or_weight_selection=True))
    finally:
        for c,_,_,_ in jobs:
            if c.poll() is None:c.terminate()
        for c,log,_,_ in jobs:
            c.wait()
            if not log.closed:log.close()

def dsw(a):
    import fcntl
    lock=(SUP/'runtime/DSW_SINGLE_GPU.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX)
    for route in ROUTES:
        logs=ROOT/'logs/startup_DSW';logs.mkdir(parents=True,exist_ok=True)
        with (logs/(route+'.log')).open('x') as log:
            subprocess.run([sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--scope','DSW',
                '--route',route],stdout=log,stderr=subprocess.STDOUT,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',PYTHONDONTWRITEBYTECODE='1'),check=True)
    save(ROOT/'acceptance/STARTUP_DSW_V1.json',dict(status='PASS_B21_S2_THREE_STARTUP_DSW_CHECKS',time=stamp()))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['worker','launch','dsw']);p.add_argument('--scope',default='DSW')
    p.add_argument('--rank',type=int,default=0);p.add_argument('--route',choices=ROUTES);a=p.parse_args();globals()[a.action](a)
