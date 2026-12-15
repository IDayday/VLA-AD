"""Execute only selected original G5 branches; deduplicate the five F epochs."""
from b21_native_setup_v1 import *
import argparse,subprocess,concurrent.futures,multiprocessing,pickle,lzma,resource


def selected_root(cfg,a):
    return Path(cfg['workflow_root'])/'selected_G_policy'/a.population/('engineering_'+a.tag if a.engineering else 'formal')


def score_init():
    native_setup('selected_G_scoring/'+str(os.getpid()),'v2')
    from b13_v2_fast_score import initialize
    initialize()


def score_case(job):
    import numpy as np
    import b13_v2_metric as metric
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    start=time.perf_counter();cpu=time.process_time();case=job['case'];token=case['token']
    cache=pickle.load(lzma.open(case['cache'],'rb'));metric.SCORER.begin((case['population'],token));rows=[]
    for slot,plans in job['plans']:
        raw=[]
        for noise,plan in enumerate(plans):
            value,states=pdm_score(cache,Trajectory(np.asarray(plan,np.float32)),metric.SAMPLING,metric.SIM,metric.SCORER,metric.TRAFFIC)
            record=value.iloc[0].to_dict();assert states.dtype==np.float64 and np.isfinite(states).all()
            record.update(token=token,log_name=cache.log_name,frame_type=cache.scene_type,
                start_time=cache.timepoint.time_s,valid=True,ego_simulated_states=states)
            raw.append(record)
        folder=Path(job['output'])/'cases'/token/f'slot{slot:02d}';folder.mkdir(parents=True,exist_ok=False)
        path=folder/'RAW.pkl';path.write_bytes(pickle.dumps(raw,protocol=4))
        from b21_pair_worker_v2 import artifact
        trajectory=artifact(folder/'TRAJECTORIES.npz',trajectories=np.asarray(plans,np.float32))
        proof=dict(status='COMPLETE_B21_SELECTED_G5_RAW_SCORE',time=stamp(),index=case['global_index'],token=token,
            population=case['population'],slot=slot,noises=5,raw=ref(path),trajectories=trajectory,
            official_float64_states_preserved=True,library=job['library'],only_selected_branch=True)
        save(folder/'COMPLETE.json',proof);rows.append(ref(folder/'COMPLETE.json'))
    folder=Path(job['output'])/'cases'/token
    save(folder/'COMPLETE.json',dict(status='COMPLETE_B21_ALL_UNIQUE_SELECTED_CASE_BRANCHES',time=stamp(),index=case['global_index'],
        token=token,rows=rows,choices_by_epoch=job['choices_by_epoch'],unique_selected_candidates=len(rows),
        CPU_seconds=time.process_time()-cpu,wall_seconds=time.perf_counter()-start,scored_trajectories=5*len(rows)))
    return dict(index=case['global_index'],unique_selected_candidates=len(rows),CPU_seconds=time.process_time()-cpu)


def choices(a):
    import numpy as np
    proof=read(a.choices);assert proof['status']=='PASS_B21_ALL_REQUIRED_F_CHOICES'
    rows=[];indices=None
    for row in proof['rows']:
        pack=np.load(row['result']['path'])
        if indices is None:indices=pack['indices'].copy()
        else:assert np.array_equal(indices,pack['indices'])
        rows.append((row['epoch'],pack['choice'].copy()))
    return indices,rows


def worker(a):
    native_setup('selected_G/'+a.population+'/'+str(a.rank))
    import numpy as np,torch
    from b13_il_library import Inputs,head
    from b10_driver_teacher import sample_chain
    sys.path.insert(0,str(ROOT/'frozen/feedback_v1'));from b16_cross_kv import CrossKV
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    start=time.perf_counter();cpu=time.process_time();cfg=read(a.config)
    group=cfg['name'].removeprefix('B21_');library_path=Path(a.library) if a.library else ROOT/group/'library/v1/COMPLETE.json'
    library=read(library_path);unit=np.load(library['artifact']['path'])['delta'];assert unit.shape==(33,384)
    ids,epochs=choices(a);expected=np.asarray(read(NV/'resources/DATA.json')['indices'][a.population],np.int64)
    if not a.engineering:
        assert np.array_equal(ids,np.sort(expected))
        if a.population=='TEST':assert read(Path(cfg['workflow_root'])/'F_FROZEN_SELECTION.json')['uses_TEST'] is False
    if a.limit:assert a.engineering;ids=ids[:a.limit]
    lookup={int(index):j for j,index in enumerate(choices(a)[0])}
    physical=read(ROOT/'resources/PHYSICAL_INPUTS_V1.json');manifest=read(physical['cases']['path']);cases=manifest['cases']
    inputs=Inputs(a.conditions or cfg['driver_conditions']);model=head();cache=CrossKV(model);root=selected_root(cfg,a)
    indices=ids[a.rank::a.world];counts=dict(scenes=0,unique_selected_candidates=0,G5_calls=0,CPU_scoring_seconds=0.)
    with concurrent.futures.ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('spawn'),initializer=score_init) as pool:
        pending=[]
        def commit(future):
            row=future.result(timeout=3600);counts['scenes']+=1;counts['CPU_scoring_seconds']+=row['CPU_seconds']
        for step,index in enumerate(indices):
            index=int(index);case=dict(cases[index]);assert case['population']==a.population
            by_epoch={str(epoch):int(values[lookup[index]]) for epoch,values in epochs};slots=sorted(set(by_epoch.values()))
            info=inputs.one(index);z=torch.tensor(info['z'],device='cuda')[None];mask=torch.tensor(info['mask'],device='cuda')
            aux=torch.tensor(info['aux'],device='cuda')[None];plans=[]
            with torch.no_grad():
                for slot in slots:
                    edited=z+mask[None,:,None].float()*torch.tensor(unit[slot],device='cuda')[None,None]
                    trajectories=[]
                    for noise in range(5):
                        cache.begin(True)
                        try:_,plan=sample_chain(model,edited,aux,case['token'],noise=noise)
                        finally:cache.end()
                        trajectories.append(plan.cpu().numpy());counts['G5_calls']+=1
                    plans.append((slot,np.asarray(trajectories,np.float32)))
            counts['unique_selected_candidates']+=len(slots)
            pending.append(pool.submit(score_case,dict(case=case,plans=plans,choices_by_epoch=by_epoch,
                output=str(root),library=ref(library_path))))
            if len(pending)>=4:commit(pending.pop(0))
            if step%8==0:save(root/f'workers/rank{a.rank:04d}/LIVE.json',dict(time=stamp(),done=step+1,total=len(indices)),replace=True)
        for future in pending:commit(future)
    torch.cuda.synchronize();assert counts['scenes']==len(indices) and counts['G5_calls']==5*counts['unique_selected_candidates']
    save(root/f'workers/rank{a.rank:04d}/COMPLETE.json',dict(status='COMPLETE_B21_SELECTED_G5_POLICY_RANK',time=stamp(),
        rank=a.rank,world=a.world,population=a.population,counts=counts,choices=ref(a.choices),library=ref(library_path),
        wall_seconds=time.perf_counter()-start,CPU_seconds=time.process_time()-cpu,whole_process_CPU_seconds=resource.getrusage(resource.RUSAGE_SELF).ru_utime+resource.getrusage(resource.RUSAGE_SELF).ru_stime,
        whole_scoring_children_CPU_seconds=resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime+resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime,
        peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),
        engineering_only=a.engineering,no_all_candidate_G_generation=True,no_teacher_or_auxiliary_G_prefix_reuse=True))


def pool(a):
    cfg=read(a.config);root=selected_root(cfg,a);devices=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    assert len(devices)==(1 if a.dsw else 16);workers=len(devices)*a.processes
    ids,_=choices(a);total=min(len(ids),a.limit) if a.limit else len(ids)
    assert total>=workers
    logs=root/'launch';logs.mkdir(parents=True,exist_ok=False);start=time.perf_counter();children=[]
    for rank,device in enumerate(devices*a.processes):
        log=(logs/f'rank{rank:04d}.log').open('x')
        cmd=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--config',a.config,'--population',a.population,
            '--choices',a.choices,'--rank',str(rank),'--world',str(workers),'--limit',str(a.limit),'--tag',a.tag]
        if a.conditions:cmd+=['--conditions',a.conditions]
        if a.library:cmd+=['--library',a.library]
        if a.engineering:cmd+=['--engineering']
        children.append((subprocess.Popen(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=device),stdout=log,stderr=subprocess.STDOUT),log,rank))
    last=-1
    while any(child.poll() is None for child,_,_ in children):
        done=0
        for _,_,rank in children:
            folder=root/f'workers/rank{rank:04d}'
            if (folder/'COMPLETE.json').exists():done+=read(folder/'COMPLETE.json')['counts']['scenes']
            elif (folder/'LIVE.json').exists():done+=read(folder/'LIVE.json')['done']
        if done>last:progress(done,total,'B21_selected_original_G5_'+a.population);last=done
        time.sleep(2 if a.engineering else 10)
    errors=[]
    for child,log,rank in children:
        rc=child.wait();log.close()
        if rc:errors.append(dict(rank=rank,exit_code=rc))
    assert not errors,errors
    rows=[read(root/f'workers/rank{rank:04d}/COMPLETE.json') for rank in range(workers)]
    assert sum(row['counts']['scenes'] for row in rows)==total
    elapsed=time.perf_counter()-start
    save(root/'COMPLETE.json',dict(status='PASS_B21_ONLY_SELECTED_G5_AND_OFFICIAL_RAW_FEEDBACK',time=stamp(),population=a.population,
        scenes=total,choices=ref(a.choices),cost=dict(wall_seconds=elapsed,allocated_GPU_hours=len(devices)*elapsed/3600,
            CPU_seconds=sum(row['CPU_seconds'] for row in rows),scoring_CPU_seconds=sum(row['counts']['CPU_scoring_seconds'] for row in rows),
            original_G5_calls=sum(row['counts']['G5_calls'] for row in rows),devices=len(devices),processes_per_GPU=a.processes),
        unique_candidates_deduplicated_across_epochs=True,choice_fixed_S0_S4=True,engineering_only=a.engineering))
    print('B21_SELECTED_G_POLICY_READY',cfg['name'],a.population,total,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['worker','pool']);p.add_argument('--config',required=True);p.add_argument('--choices',required=True)
    p.add_argument('--population',choices=['TRAIN','TUNE','TEST'],default='TUNE');p.add_argument('--conditions',default='');p.add_argument('--library',default='')
    p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=1);p.add_argument('--processes',type=int,default=4)
    p.add_argument('--limit',type=int,default=0);p.add_argument('--tag',default='DSW');p.add_argument('--engineering',action='store_true');p.add_argument('--dsw',action='store_true')
    a=p.parse_args();(worker if a.action=='worker' else pool)(a)
