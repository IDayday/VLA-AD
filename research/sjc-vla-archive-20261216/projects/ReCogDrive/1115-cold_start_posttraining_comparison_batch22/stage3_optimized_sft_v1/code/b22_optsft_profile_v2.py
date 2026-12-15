"""Short CPU/CUDA trace, separate from throughput and formal training courses."""
from b22_optsft_common_v1 import *
import argparse,contextlib,runpy,socket,subprocess

def rank(a):
    setup('optsft_profile/'+a.backend+'/'+str(a.rank))
    import torch,torch.distributed as dist
    from torch.profiler import profile,ProfilerActivity,record_function
    from b22_optsft_model_v1 import Model,Reader
    from b22_model_v2 import Model as Native
    group='B22-OPT-SFT-NAT';trial='PROFILE_V2';cfg=ROOT/'configs'/group/(trial+'.json')
    if not cfg.exists() and a.world==1:save(cfg,dict(read(ROOT/'configs'/group/'FORMAL_V1.json'),trial=trial))
    out=ROOT/'engineering/profiler_v2'/('DSW' if a.world==1 else 'actual16')/a.backend
    out.mkdir(parents=True,exist_ok=True)
    def wrap(owner,name,label):
        original=getattr(owner,name)
        def wrapped(*args,**kwargs):
            with record_function(label):return original(*args,**kwargs)
        setattr(owner,name,wrapped)
    if a.rank==0:
        wrap(Model,'forward','phase_forward_optimized')
        wrap(Native,'forward','phase_forward_native')
        wrap(torch.Tensor,'backward','phase_backward')
        wrap(torch.nn.utils,'clip_grad_norm_','phase_gradient_clip')
        wrap(torch.optim.AdamW,'step','phase_optimizer')
        wrap(Reader,'batch','phase_input_read_and_pin')
        wrap(dist,'all_reduce','phase_explicit_finite_allreduce')
        wrap(torch,'save','phase_checkpoint_save')
    sys.argv=[str(ROOT/'code/b22_optsft_train_v2.py'),'rank','--group',group,'--trial',trial,
        '--scope',('DSW_profile_' if a.world==1 else 'profile16_')+a.backend,'--world',str(a.world),
        '--rank',str(a.rank),'--target','8','--backend',a.backend,'--microbatch',str(a.microbatch)]
    context=profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],record_shapes=False,with_stack=False,profile_memory=False) if a.rank==0 else contextlib.nullcontext(None)
    with context as trace:
        runpy.run_path(str(ROOT/'code/b22_optsft_train_v2.py'),run_name='__main__')
    if a.rank==0:
        path=out/'TRACE.json';trace.export_chrome_trace(str(path))
        rows=[]
        for k in trace.key_averages():
            if k.key.startswith('phase_') or 'nccl' in k.key.lower():
                rows.append(dict(name=k.key,count=k.count,CPU_total_us=k.cpu_time_total,CPU_self_us=k.self_cpu_time_total,
                    device_total_us=getattr(k,'device_time_total',0.),device_self_us=getattr(k,'self_device_time_total',0.)))
        save(out/'COMPLETE.json',dict(status='PASS_OPTSFT_SHORT_PROFILER_NOT_THROUGHPUT',time=stamp(),
            actual_world=a.world,backend=a.backend,microbatch=a.microbatch,rows=rows,trace=ref(path),
            includes_initialization_and_checkpoint_explicitly=True,not_formal_training=True,
            range_times_can_overlap_not_additive_end_to_end=True,captured_rank=0,
            DSW_has_no_distributed_communication=a.world==1,CUDA_kernel_and_CPU_launch_not_equated=True))
        print('OPTSFT_SHORT_PROFILE_READY',a.world,a.backend,flush=True)

def pool(a):
    assert len(os.environ['CUDA_VISIBLE_DEVICES'].split(','))==16
    cfg=ROOT/'configs/B22-OPT-SFT-NAT/PROFILE_V2.json'
    if not cfg.exists():save(cfg,dict(read(ROOT/'configs/B22-OPT-SFT-NAT/FORMAL_V1.json'),trial='PROFILE_V2'))
    folder=ROOT/'engineering/profiler_v2/actual16'/a.backend/'launch';folder.mkdir(parents=True,exist_ok=False)
    with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    children=[]
    try:
        for rank,device in enumerate(os.environ['CUDA_VISIBLE_DEVICES'].split(',')):
            f=(folder/f'rank{rank:02d}.log').open('x');p=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'rank',
                '--world','16','--rank',str(rank),'--backend',a.backend,'--microbatch',str(a.microbatch)],stdout=f,stderr=subprocess.STDOUT,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,MASTER_ADDR='127.0.0.1',MASTER_PORT=str(port)))
            children.append((p,f))
        while any(p.poll() is None for p,_ in children):
            bad=[p.returncode for p,_ in children if p.poll() not in [None,0]]
            if bad:raise RuntimeError(bad)
            time.sleep(2)
        assert all(p.wait()==0 for p,_ in children)
    finally:
        for p,_ in children:
            if p.poll() is None:p.terminate()
        for p,f in children:
            try:p.wait(timeout=60)
            except subprocess.TimeoutExpired:p.kill();p.wait()
            f.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['rank','pool']);p.add_argument('--world',type=int,default=1)
    p.add_argument('--rank',type=int,default=0);p.add_argument('--backend',choices=['native','optimized'],required=True)
    p.add_argument('--microbatch',type=int,default=1);a=p.parse_args();rank(a) if a.action=='rank' else pool(a)
