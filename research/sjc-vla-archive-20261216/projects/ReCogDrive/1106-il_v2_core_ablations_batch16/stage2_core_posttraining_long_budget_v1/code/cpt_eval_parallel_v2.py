"""2/3/4 processes per device; calls the unchanged accepted evaluator kernel.

Numerical model, Reader, noise seeding and five-noise generation are unchanged.
Engineering scopes instrument initialization, actual input reads and device memory.
"""
from cpt_common_v1 import *
import argparse, subprocess, resource

def worker(a):
    setup('parallel_eval_worker/'+a.scope+'/'+str(a.rank))
    import torch
    import cpt_model_v1 as model_module
    import cpt_evaluate_v1 as accepted
    torch.set_num_threads(1)
    torch.cuda.reset_peak_memory_stats()
    start=time.monotonic();before=resource.getrusage(resource.RUSAGE_SELF)
    original_reader=model_module.Reader
    original_model=model_module.Model
    active={};stats=dict(input_read_wall_seconds=0.,input_read_CPU_seconds=0.,input_reads=0)
    ready=False;steady_start=None
    base=accepted.location(a)
    proof=read(ROOT/'runs'/a.experiment/'formal'/f'U{a.update:08d}_COMPLETE.json')
    class Model(original_model):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs);active['model']=self
    class Reader(original_reader):
        def one(self,row,language=False,need_base=True):
            nonlocal ready,steady_start
            if not ready:
                # One warm scene is discarded; trajectory() restores its token/noise RNG.
                item=super().one(row,language=language,need_base=need_base)
                model=active['model']
                with torch.no_grad():
                    hidden=model.hidden(item)
                    model.trajectory(hidden,item['aux'][None].cuda(),row['token'],0)
                torch.cuda.synchronize();del hidden,item
                save(base/'generation/parallel_ready'/f'rank{a.rank:03d}.json',dict(
                    status='READY_AFTER_UNCHANGED_MODEL_LOAD_AND_ONE_WARM_SCENE',rank=a.rank,
                    initialization_seconds=time.monotonic()-start,model_source=ref(ROOT/'runs'/a.experiment/'formal'/f'U{a.update:08d}_COMPLETE.json')))
                while not Path(a.go).exists():time.sleep(.05)
                steady_start=time.monotonic();ready=True
            tick=time.monotonic();cpu=time.process_time()
            value=super().one(row,language=language,need_base=need_base)
            stats['input_read_CPU_seconds']+=time.process_time()-cpu
            stats['input_read_wall_seconds']+=time.monotonic()-tick
            stats['input_reads']+=1
            return value
    model_module.Model=Model;model_module.Reader=Reader
    accepted.generate(a)
    torch.cuda.synchronize()
    after=resource.getrusage(resource.RUSAGE_SELF)
    save(base/'generation/parallel_stats'/f'rank{a.rank:03d}.json',dict(
        status='COMPLETE_UNCHANGED_KERNEL_PARALLEL_EVALUATION_WORKER',rank=a.rank,world=a.world,
        worker_wall_seconds=time.monotonic()-start,
        steady_wall_seconds=time.monotonic()-steady_start if steady_start else None,
        measured_process_CPU_seconds=after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime,
        major_faults=after.ru_majflt-before.ru_majflt,minor_faults=after.ru_minflt-before.ru_minflt,
        input_blocks=after.ru_inblock-before.ru_inblock,output_blocks=after.ru_oublock-before.ru_oublock,
        peak_RSS_KiB=after.ru_maxrss,peak_Torch_GPU_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
        peak_Torch_GPU_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
        input_wait_interpretation='Reader wall minus Reader CPU is an input-wait proxy, not pure disk I/O wait',
        **stats))

def pool(a):
    import numpy as np
    setup('parallel_eval_parent/'+a.scope)
    import torch
    torch.set_num_threads(1)
    import cpt_evaluate_v1 as accepted
    devices=os.environ.get('CUDA_VISIBLE_DEVICES','0').split(',')
    assert len(devices)==(1 if a.dsw else 16)
    assert a.processes in [2,3,4]
    assert a.scope!='formal' or (len(devices)==16 and not a.dsw)
    workers=len(devices)*a.processes
    base=accepted.location(a)
    launch=base/'generation'/f'parallel_launch_p{a.processes}'
    launch.mkdir(parents=True,exist_ok=False)
    go=launch/'GO.json';children=[]
    initial_free,total=torch.cuda.mem_get_info();peak_device_used=total-initial_free
    start=time.monotonic();steady_start=None
    for rank,device in enumerate(devices*a.processes):
        log=(launch/f'rank{rank:03d}.log').open('x')
        cmd=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--experiment',a.experiment,
             '--update',str(a.update),'--population',a.population,'--scope',a.scope,
             '--rank',str(rank),'--world',str(workers),'--processes',str(a.processes),
             '--case-limit',str(a.case_limit),'--go',str(go)]
        children.append((subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=device)),log,rank))
    while any(child.poll() is None for child,_,_ in children):
        ready=list((base/'generation/parallel_ready').glob('rank*.json'))
        if not go.exists() and (len(ready)==workers or any(child.poll() not in (None,0) for child,_,_ in children)):
            steady_start=time.monotonic()
            save(go,dict(time=stamp(),ready=len(ready),expected=workers))
        free,capacity=torch.cuda.mem_get_info()
        peak_device_used=max(peak_device_used,capacity-free)
        count=0
        for _,_,rank in children:
            done=base/'generation/workers'/f'rank{rank:03d}_V4.json'
            live=base/'generation/workers'/f'rank{rank:03d}_LIVE_V4.json'
            if done.exists():count+=read(done)['scenes']
            elif live.exists():count+=read(live)['completed']
        progress(count,a.case_limit or len(read(NV/'resources/DATA.json')['indices'][a.population]),
                 'parallel_native_plans_'+a.experiment+'_'+a.population+'_'+a.scope+'_p'+str(a.processes))
        time.sleep(.5)
    errors=[]
    for child,log,rank in children:
        rc=child.wait();log.close()
        if rc:errors.append(dict(rank=rank,returncode=rc,log=str(launch/f'rank{rank:03d}.log')))
    assert not errors,errors
    assert steady_start is not None
    elapsed=time.monotonic()-start;steady=time.monotonic()-steady_start
    stats=[read(base/'generation/parallel_stats'/f'rank{k:03d}.json') for k in range(workers)]
    scenes=sum(read(base/'generation/workers'/f'rank{k:03d}_V4.json')['scenes'] for k in range(workers))
    expected=a.case_limit or len(read(NV/'resources/DATA.json')['indices'][a.population])
    assert scenes==expected
    save(base/'generation/COMPLETE.json',dict(status='COMPLETE_NATIVE_FULL_POPULATION_PLANS',population=a.population,
        world=workers,actual_gpus=len(devices),processes_per_GPU=a.processes,scenes=scenes,
        five_noises=True,engineering_only=a.scope!='formal',unchanged_accepted_generation_kernel=True,
        full_launch_wall_seconds=elapsed,steady_wall_seconds=steady,
        launch_scenes_per_second=scenes/elapsed,steady_scenes_per_second=scenes/steady,
        device0_observed_peak_used_GiB=peak_device_used/2**30,
        device0_before_used_GiB=(total-initial_free)/2**30,
        memory_measurement='torch mem_get_info device0 sampled every0.5s; includes coordinator and contexts, not summed segment peaks',
        workers=stats,original_kernel=ref(ROOT/'code/cpt_evaluate_v1.py')))
    print('CPT_PARALLEL_GENERATION_COMPLETE',a.experiment,a.processes,len(devices),scenes,elapsed,steady,flush=True)

def benchmark():
    import numpy as np
    folder=ROOT/'engineering/evaluation_parallel_234_v1';folder.mkdir(parents=True,exist_ok=False)
    data=read(NV/'resources/DATA.json');ids=data['indices']['TUNE'][:128]
    save(folder/'FROZEN_PANEL_V1.json',dict(status='FROZEN_ACTUAL_TUNE_PANEL_BEFORE_TIMING',time=stamp(),
        indices=ids,noises=list(range(5)),processes_per_GPU=[2,3,4],experiments=['S248','S249'],
        update=1341,training_seed_unchanged=20261027,case_count=128,
        neither_original_images_latency_nor_training_overlap_test=True,
        compare_accepted_old_kernel=True))
    rows=[]
    for experiment in ['S248','S249']:
        original=ROOT/'evaluation'/experiment/'U00001341/TUNE'
        assert read(original/'COMPLETE.json')['scenes']==17475
        accepted_scores=np.load(read(original/'COMPLETE.json')['result']['path'])
        positions={int(i):j for j,i in enumerate(sorted(data['indices']['TUNE']))}
        for pp in [2,3,4]:
            a=argparse.Namespace(experiment=experiment,update=1341,population='TUNE',scope=f'parallel_dsw_{experiment}_p{pp}_v1',
                 processes=pp,case_limit=128,rank=0,world=1,go='',dsw=True,training_scope='',limit=0)
            pool(a)
            import cpt_evaluate_v1 as accepted
            path=accepted.location(a);timing=read(path/'generation/COMPLETE.json')
            maxerr=0.;equal=True
            for i in ids:
                token=data['rows'][i]['token']
                new=read(path/'generation/cases'/token/'COMPLETE.json')
                old=read(original/'generation/cases'/token/'COMPLETE.json')
                x=np.load(new['array']['path']);y=np.load(old['array']['path'])
                assert x.shape==y.shape==(5,8,3) and new['noises']==old['noises']==list(range(5))
                assert new['model_source']==old['model_source']
                maxerr=max(maxerr,float(np.max(np.abs(x-y))))
                equal=equal and np.array_equal(x,y)
            # Strict equality certifies identical deterministic evaluator inputs.
            # Reuse their already accepted real scores, without new approximate labels.
            assert equal and maxerr==0.,('parallel changed native trajectories',experiment,pp,maxerr)
            scores=accepted_scores[[positions[int(i)] for i in ids]]
            row=dict(experiment=experiment,processes_per_GPU=pp,scenes=128,noises=5,
                bitwise_trajectory_equal_to_accepted_kernel=True,maximum_trajectory_error=maxerr,
                noise_and_model_identity_equal=True,scoring_input_exactly_identical=True,
                accepted_real_full_policy_score_mean_on_panel=float(scores.mean()),
                scoring='Exact same five-noise native trajectories and frozen official evaluator; reuse accepted full-policy scores including external panel neighbours',
                timing=timing,source=str(path/'generation/COMPLETE.json'))
            rows.append(row);save(folder/f'{experiment}_p{pp}_V1.json',row)
            print(json.dumps(dict(event='CPT_DSW_PARALLEL_PANEL_PASSED',experiment=experiment,processes=pp,
                 full_wall=timing['full_launch_wall_seconds'],steady=timing['steady_wall_seconds'],
                 throughput=timing['steady_scenes_per_second'],peak_GiB=timing['device0_observed_peak_used_GiB'])),flush=True)
    selected={exp:max([r for r in rows if r['experiment']==exp],key=lambda r:r['timing']['steady_scenes_per_second'])['processes_per_GPU'] for exp in ['S248','S249']}
    save(folder/'COMPLETE.json',dict(status='PASS_DSW_ACTUAL_EVALUATION_2_3_4_PROCESSES_STRICT_PARITY',
        time=stamp(),rows=rows,selected_per_kind=selected,not_yet_true16_verified=True,
        unchanged_scientific_settings=True,CPU_IO_wait_is_input_proxy_and_fault_counters_not_device_utilization=True))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['worker','pool','benchmark'])
    p.add_argument('--experiment',default='S248');p.add_argument('--update',type=int,default=1341)
    p.add_argument('--population',default='TUNE');p.add_argument('--scope',default='formal')
    p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=1)
    p.add_argument('--processes',type=int,default=2);p.add_argument('--case-limit',type=int,default=0)
    p.add_argument('--limit',type=int,default=0);p.add_argument('--training-scope',default='')
    p.add_argument('--go',default='');p.add_argument('--dsw',action='store_true');a=p.parse_args()
    {'worker':worker,'pool':pool,'benchmark':lambda _:benchmark()}[a.mode](a)
