"""Short, separate algorithmic FLOPs probes of the executed cached raw runtime."""
from ic_common_v2 import *
import argparse,subprocess,socket

def counter_result(counter):
    x=counter.result()
    return x

def collect_eager(model,payload,route,case,breakdown=False):
    from b21_flop_counter_v4 import CounterMode
    import b11_e2e_runtime as native
    import torch
    rows={};restores=[]
    def wrapper(obj,key,label):
        original=getattr(obj,key)
        def forward(*args,**kwargs):
            with CounterMode() as c:out=original(*args,**kwargs)
            rows.setdefault(label,[]).append(counter_result(c));return out
        setattr(obj,key,forward);restores.append((obj,key,original))
    if breakdown:
        wrapper(model.backbone.model,'forward','ReCogDrive_visual_connector_VLM')
        wrapper(model.head.feature_encoder,'forward','interface_projection')
        if model.image_backbone is not None:
            wrapper(model.image_backbone,'forward','DrivoR_front_visual')
            wrapper(model.hist_encoding,'forward','DrivoR_vehicle_encoder')
            wrapper(model.parts['position'],'forward','candidate_query_encoding')
            wrapper(model.parts['attention'],'forward','joint_F_attention')
            for key,head in model.parts['heads'].items():wrapper(head,'forward','F_six_component_heads')
        if model.model is not None:wrapper(model.model,'forward','A_three_step_behavior')
        if route=='BASE33_F':wrapper(model,'chain','Base33_G5_all_candidates')
        else:wrapper(native,'chain','selected_original_G5')
    elif model.image_backbone is not None:
        # Torch dispatch modes are thread-local. DINO runs in the existing
        # worker thread, so capture that entire disjoint branch explicitly.
        wrapper(model,'visual_features','parallel_DINO_and_vehicle_branch')
    try:
        if breakdown:
            result=model.run(payload(case),variant=read(ROOT/'manifests/PROTOCOL.json')['variants'][route])
        else:
            with CounterMode() as c:
                result=model.run(payload(case),variant=read(ROOT/'manifests/PROTOCOL.json')['variants'][route])
            rows['main_request_thread']=[counter_result(c)]
    finally:
        for obj,key,original in reversed(restores):setattr(obj,key,original)
    return result,rows

def collect(model,payload,route,case,breakdown=False):
    import torch
    with torch._dynamo.config.patch(disable=True):
        return collect_eager(model,payload,route,case,breakdown=breakdown)


def summarize(rows):
    return dict(registered_matrix_FLOPs=sum(x['registered_kernel_FLOPs'] for v in rows.values() for x in v),
        scalar_estimated_FLOPs=sum(x['estimated_scalar_FLOPs'] for v in rows.values() for x in v),
        model_algorithmic_FLOPs=sum(x['covered_FLOPs_including_estimates'] for v in rows.values() for x in v),
        formula_errors=[x['formula_errors'] for v in rows.values() for x in v if x['formula_errors']],
        uncovered={k:sum(x['uncovered_operators'].get(k,0) for v in rows.values() for x in v)
            for k in sorted({k for v in rows.values() for x in v for k in x['uncovered_operators']})})

def worker(a):
    import torch,numpy as np
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.device_count()==1
    setup('profile/'+a.route+'/'+str(a.rank))
    sys.path.insert(0,str(ROOT/'code'))
    p=read(ROOT/'manifests/PROTOCOL.json');cases={r['index']:r for r in p['cases']}
    model,payload=runtime(a.route)
    output=ROOT/'profiles_v4'/a.scope/a.route/f'rank{a.rank:02}';output.mkdir(parents=True,exist_ok=False)
    ids=p['main_indices'][a.rank::a.world] if a.scope=='formal' else [p['main_indices'][0]]
    rows=[]
    try:
        cold,cold_counts=collect(model,payload,a.route,cases[ids[0]])
        save(output/'FIRST_REQUEST_COUNTS.json',dict(status='COLLECTED_FIRST_REQUEST_NOT_STEADY',
            time=stamp(),counts=cold_counts,summary=summarize(cold_counts),
            includes_lazy_constant_projection_preparation=True,not_amortized_into_each_request=True))
        for index in ids:
            case=cases[index]
            capture={}
            def capture_A(module,args,out):
                capture['candidate_behavior_trajectories']=out['trajectory'].detach().float().cpu().numpy().tolist()
                capture['preview_noise_draws']=args[0]['probe'].detach().float().cpu().numpy().tolist()
            handle=model.model.register_forward_hook(capture_A) if model.model is not None else None
            try:
                reference=model.run(payload(case),variant=p['variants'][a.route],keep=True)
                if model.last['scores'] is not None:capture['all_joint_scores']=model.last['scores'].numpy()[0].tolist()
                if a.route=='BASE33_F':
                    capture['actual_all_candidate_trajectories']=model.last_actual_plans.numpy().tolist()
                    capture['candidate_noise_indices']=[0]+[1000003+k-1 for k in range(1,33)]
                capture['S0_choice']=reference['choice']
            finally:
                if handle is not None:handle.remove()
                model.last=None
            profiled,counts=collect(model,payload,a.route,case)
            second,stages=collect(model,payload,a.route,case,breakdown=True)
            assert reference['choice']==profiled['choice']==second['choice']
            errors=[float(abs(np.asarray(q['trajectory'])-np.asarray(reference['trajectory'])).max()) for q in [profiled,second]]
            assert max(errors)<2e-4,(a.route,index,errors)
            total=summarize(counts);parts={k:summarize({k:v}) for k,v in stages.items()}
            assert not total['formula_errors']
            const=getattr(model.proxy_cache,'projections',{}) if model.model is not None else {}
            record=dict(index=index,token=case['token'],candidate_capture=capture,total=total,stages=parts,
                residual_registered_matrix_FLOPs=total['registered_matrix_FLOPs']-sum(v['registered_matrix_FLOPs'] for v in parts.values()),
                residual_scalar_estimated_FLOPs=total['scalar_estimated_FLOPs']-sum(v['scalar_estimated_FLOPs'] for v in parts.values()),
                choice=reference['choice'],profile_output_max_error=max(errors),
                reference_trajectory=reference['trajectory'],profiled_trajectory=profiled['trajectory'],
                stage_profiled_trajectory=second['trajectory'],
                constant_projection_cache_bytes=sum(v.numel()*v.element_size() for v in const.values()),
                cross_KV_cache_hits=reference['cross_KV_cache_hits'],
                all_33_joint_candidates=a.route!='IL_BASE',batch_size1=True)
            save(output/f'case{index:06d}.json',dict(record,full_total_counts=counts,full_stage_counts=stages))
            rows.append(record)
            save(output/'LIVE.json',dict(time=stamp(),done=len(rows),total=len(ids)),replace=True)
            print('B21_S2_PROFILE_CASE',a.route,index,total['model_algorithmic_FLOPs'],total['uncovered'],flush=True)
        save(output/'COMPLETE.json',dict(status='COLLECTED_B21_S2_ACTUAL_RUNTIME_FLOPS_REQUIRES_COVERAGE_REVIEW',time=stamp(),
            route=a.route,rows=rows,rank=a.rank,world=a.world,scope=a.scope,MAC_FLOPs=2,
            no_profiler_in_formal_timing=True,thread_local_parallel_branch_counted_separately=True,
            total_and_breakdown_are_separate_runs_not_summed_together=True,
            not_hardware_instruction_count=True,actual_optimized_runtime_used=True,
            caching_and_affine_operations_preserved=True,
            compilation_disabled_only_inside_algorithmic_counter=True,
            uninstrumented_compiled_output_compared_per_case=True,
            no_unoptimized_single_candidate_times33_estimate=True,
            hardware=dict(device=torch.cuda.get_device_name(0),pod=socket.gethostname(),torch=torch.__version__)))
    finally:model.pool.shutdown(wait=True)

def launch(a):
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16
    assert read(ROOT/'timing_v2/REAL16/COMPLETE.json')['status']=='PASS_B21_S2_ALL_CARDS_ALL_ROUTES_GATE'
    root=ROOT/'profiles_v4/formal'/a.route/'launcher';root.mkdir(parents=True,exist_ok=False);jobs=[]
    cpus=sorted(os.sched_getaffinity(0));assert len(cpus)>=128
    try:
        for rank,device in enumerate(devices):
            log=(root/f'rank{rank:02}.log').open('x');own=cpus[rank*8:(rank+1)*8]
            def pin(allowed=own):os.sched_setaffinity(0,allowed)
            cmd=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--scope','formal','--route',a.route,'--rank',str(rank),'--world','16']
            jobs.append((subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,preexec_fn=pin,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,PYTHONDONTWRITEBYTECODE='1')),log,rank))
        while any(c.poll() is None for c,_,_ in jobs):
            bad=[(r,c.returncode) for c,_,r in jobs if c.poll() not in [None,0]];assert not bad,bad
            done=0
            for _,_,rank in jobs:
                f=ROOT/'profiles_v4/formal'/a.route/f'rank{rank:02}'
                q=f/'COMPLETE.json' if (f/'COMPLETE.json').exists() else f/'LIVE.json'
                if q.exists():d=read(q);done+=len(d['rows']) if 'rows' in d else d['done']
            progress(done,128,'B21_S2_actual_FLOPs_'+a.route);time.sleep(15)
        assert all(c.returncode==0 for c,_,_ in jobs)
        rows=[]
        for _,_,rank in jobs:rows.extend(read(ROOT/'profiles_v4/formal'/a.route/f'rank{rank:02}/COMPLETE.json')['rows'])
        assert sorted(r['index'] for r in rows)==sorted(read(ROOT/'manifests/PROTOCOL.json')['main_indices'])
        save(ROOT/'profiles_v4/formal'/a.route/'COMPLETE.json',dict(status='COLLECTED_B21_S2_ALL_128_ACTUAL_REQUEST_FLOPS_AWAIT_REVIEW',
            time=stamp(),route=a.route,rows=rows,scenes=128,replicas_are_shards_not_single_request_multi_GPU=True))
    finally:
        for c,_,_ in jobs:
            if c.poll() is None:c.terminate()
        for c,log,_ in jobs:
            try:c.wait(timeout=30)
            except subprocess.TimeoutExpired:c.kill();c.wait()
            log.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['worker','launch']);p.add_argument('--route',required=True,choices=ROUTES)
    p.add_argument('--scope',default='DSW',choices=['DSW','formal']);p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=1)
    a=p.parse_args();globals()[a.action](a)
