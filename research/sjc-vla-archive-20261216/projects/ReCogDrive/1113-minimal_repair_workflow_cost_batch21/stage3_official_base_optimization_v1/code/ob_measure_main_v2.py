"""Fixed historical implementations; fresh raw images and route-only processes."""
from ob_common_v1 import *
ROUTES=['K32_MAIN']

def runtime(route):
    assert route=='K32_MAIN'
    from ob_main_graph_v5 import make_runtime
    model=make_runtime()
    from runtime_perf import payload
    return model,payload

import argparse, subprocess, socket

def worker(a):
    import numpy as np
    import torch
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.device_count()==1
    if a.scope=='DSW':assert socket.gethostname().startswith('dsw-')
    p=read(S2/'manifests/PROTOCOL.json');variant=p['variants'][a.route]
    out=ROOT/'main_graph_timing_v2'/a.scope/f'card{a.card:02}'/a.route;out.mkdir(parents=True,exist_ok=False)
    model,payload=runtime(a.route)
    cases={r['index']:r for r in p['cases']}
    z=np.load(p['reference_sources'][a.route]['reference']['path'])
    gold=z['trajectories'];wanted=z['choices'];where={int(i):j for j,i in enumerate(z['indices'])}
    ids=p['main_indices'] if a.scope=='formal' else [p['main_indices'][j] for j in [0,1,32,127]]
    actual=[];checks=[];picked=[];candidate_replays=[]
    try:
        # Isolate correctness from the timing window and retain all five noises.
        for i in ids:
            plans=[];choices=[];candidates=[]
            for n in range(5):
                r=model.run(payload(cases[i]),variant=variant,keep=True,output_noise=n)
                value=np.asarray(r['trajectory'],np.float32)
                assert r['choice']==int(wanted[where[i],n]),(a.route,i,n,r['choice'],wanted[where[i],n])
                error=float(abs(value-gold[where[i],n]).max())
                assert error<2e-4,(a.route,i,n,error)
                plans.append(value);choices.append(r['choice'])
                if a.route=='BASE33_F':
                    full=model.last_actual_plans.numpy().copy()
                    assert full.shape==(33,8,3)
                    candidates.append(full)
            actual.append(plans);picked.append(choices)
            if candidates:candidate_replays.append(candidates)
            checks.append(dict(index=i,choice_exact_all5=True,maximum_trajectory_error=float(abs(np.asarray(plans)-gold[where[i]]).max())))
            save(out/'VALIDATION_LIVE.json',dict(time=stamp(),done=len(checks),total=len(ids)),replace=True)
        path=out/'VALIDATION.npz'
        with path.open('xb') as f:np.savez(f,indices=np.asarray(ids),trajectories=np.asarray(actual),
            reference=np.asarray([gold[where[i]] for i in ids]),choices=np.asarray(picked),
            Base33_all_candidates=np.asarray(candidate_replays))
        model.last=None
        if a.scope!='formal':
            save(out/'COMPLETE.json',dict(status='PASS_B21_S3_GRAPH_RAW_ROUTE_FUNCTIONAL_GATE',time=stamp(),
                route=a.route,card=a.card,scope=a.scope,checks=checks,validation=ref(path),
                variant=variant,physical_device=os.getenv('IC_PHYSICAL_DEVICE','DSW'),
                not_a_latency_result=True))
            print('B21_S3_GRAPH_RAW_ROUTE_GATE_PASS',a.route,a.scope,a.card,flush=True);return
        torch.cuda.empty_cache()
        warm=[]
        for j in range(32):
            warm.append(model.run(payload(cases[p['warm_indices'][j%16]]),variant=variant)['end_to_end_ms'])
        from concurrent.futures import ThreadPoolExecutor
        rows=[]
        def load(case):
            begin=time.perf_counter();raw=payload(case);raw['ic_file_read_begin']=begin
            raw['ic_file_read_end']=time.perf_counter();return raw
        with ThreadPoolExecutor(1) as reader:
            for rep in range(5):
                order=np.random.default_rng(2026111380+rep).permutation(ids).tolist()
                future=reader.submit(load,cases[order[0]])
                for j,i in enumerate(order):
                    begin=time.perf_counter();raw=future.result();wait=1000*(time.perf_counter()-begin)
                    if j+1<len(order):future=reader.submit(load,cases[order[j+1]])
                    r=model.run(raw,variant=variant)
                    end=time.perf_counter()
                    assert r['choice']==int(wanted[where[i],0])
                    assert float(abs(np.asarray(r['trajectory'])-gold[where[i],0]).max())<2e-4
                    r.update(repetition=rep,input_wait_ms=wait,
                        file_read_to_host_output_ms=1000*(end-raw['ic_file_read_begin']),
                        consumer_wait_to_host_output_ms=1000*(end-begin),
                        prefetch_lead_ms=1000*max(0.,begin-raw['ic_file_read_end']),
                        page_cache_not_manipulated=True)
                    rows.append(r)
                    if len(rows)%16==0:save(out/'LIVE.json',dict(time=stamp(),done=len(rows),total=640),replace=True)
        timing=out/'TIMINGS.json';save(timing,dict(rows=rows))
        save(out/'COMPLETE.json',dict(status='COMPLETE_B21_S3_GRAPH_FIXED_RAW_TIMING_AWAIT_AUDIT',time=stamp(),
            route=a.route,scope=a.scope,card=a.card,variant=variant,scenes=128,repetitions=5,requests=640,
            warmup_requests=32,warmup_ms=warm,checks=checks,validation=ref(path),timings=ref(timing),
            hardware=dict(device=torch.cuda.get_device_name(0),pod=socket.gethostname(),
                memory_bytes=torch.cuda.get_device_properties(0).total_memory,torch=torch.__version__,
                CPU_affinity=sorted(os.sched_getaffinity(0)),physical_device=os.getenv('IC_PHYSICAL_DEVICE')),
            raw_JPEG_decode_every_request=True,no_profile_inside_timing=True,
            original_historical_variant_fixed=True,graph_execution=model.stage3_graph_metadata,no_cached_feature_or_trajectory_timing_input=True,
            all_candidates_jointly_scored=a.route!='IL_BASE',
            Base33_outputs_existing_selected_G_only=a.route=='BASE33_F',
            auxiliary_is_not_original_G_prefix=True,
            file_read_boundary_includes_prefetch_lead_and_not_same_as_serial_disk_latency=True))
        print('B21_S3_GRAPH_FIXED_RAW_TIMING_DONE',a.route,a.card,flush=True)
    finally:
        from ob_main_graph_v5 import close_runtime
        close_runtime(model)

def card(a):
    p=read(S2/'manifests/PROTOCOL.json');order=ROUTES[a.card%3:]+ROUTES[:a.card%3]
    root=ROOT/'main_graph_timing_v2'/a.scope/f'card{a.card:02}';root.mkdir(parents=True,exist_ok=True)
    for route in order:
        with (root/(route+'.log')).open('x') as log:
            subprocess.run([sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker',
                '--route',route,'--scope',a.scope,'--card',str(a.card)],stdout=log,stderr=subprocess.STDOUT,check=True)
    save(root/'COMPLETE.json',dict(status='PASS_B21_S3_GRAPH_ALL_THREE_ROUTES_ON_SAME_CARD',time=stamp(),card=a.card,order=order))

def launch(a):
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');cpus=sorted(os.sched_getaffinity(0))
    assert len(devices)==16 and len(cpus)>=128
    assert read(ROOT/'acceptance/DSW_MAIN_GRAPH_V5.json')['status']=='PASS_S3_STATIC_A3_AND_SELECTED_G5_GRAPHS_DSW'
    if a.scope=='formal':assert read(ROOT/'main_graph_timing_v2/REAL16/COMPLETE.json')['status']=='PASS_B21_S3_GRAPH_ALL_CARDS_ALL_ROUTES_GATE'
    folder=ROOT/'main_graph_timing_v2'/a.scope/'launcher';folder.mkdir(parents=True,exist_ok=False);jobs=[]
    try:
        for rank,device in enumerate(devices):
            log=(folder/f'card{rank:02}.log').open('x');own=cpus[8*rank:8*(rank+1)]
            def pin(allowed=own):os.sched_setaffinity(0,allowed)
            child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'card','--scope',a.scope,'--card',str(rank)],
                stdout=log,stderr=subprocess.STDOUT,preexec_fn=pin,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,IC_PHYSICAL_DEVICE=device,PYTHONDONTWRITEBYTECODE='1'))
            jobs.append((child,log,rank))
        total=16*len(ROUTES)*(640 if a.scope=='formal' else 4)
        while any(c.poll() is None for c,_,_ in jobs):
            bad=[(r,c.returncode) for c,_,r in jobs if c.poll() not in [None,0]]
            assert not bad,bad
            done=0
            for _,_,rank in jobs:
                for route in ROUTES:
                    f=ROOT/'main_graph_timing_v2'/a.scope/f'card{rank:02}'/route
                    if (f/'COMPLETE.json').exists():done+=640 if a.scope=='formal' else 4
                    else:
                        q=f/('LIVE.json' if a.scope=='formal' else 'VALIDATION_LIVE.json')
                        if q.exists():done+=read(q)['done']
            progress(done,total,'B21_S3_GRAPH_three_routes_'+a.scope);time.sleep(15)
        assert all(c.returncode==0 for c,_,_ in jobs)
        save(ROOT/'main_graph_timing_v2'/a.scope/'COMPLETE.json',dict(status='PASS_B21_S3_GRAPH_ALL_CARDS_ALL_ROUTES_GATE' if a.scope=='REAL16' else 'COMPLETE_B21_S3_GRAPH_ALL_RAW_TIMINGS_AWAIT_AUDIT',
            time=stamp(),replicas=16,primary_card=0,scope=a.scope))
    finally:
        for c,_,_ in jobs:
            if c.poll() is None:c.terminate()
        for c,log,_ in jobs:
            try:c.wait(timeout=30)
            except subprocess.TimeoutExpired:c.kill();c.wait()
            log.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['worker','card','launch'])
    p.add_argument('--scope',default='DSW',choices=['DSW','REAL16','formal']);p.add_argument('--card',type=int,default=0)
    p.add_argument('--route',choices=ROUTES);a=p.parse_args();globals()[a.action](a)
