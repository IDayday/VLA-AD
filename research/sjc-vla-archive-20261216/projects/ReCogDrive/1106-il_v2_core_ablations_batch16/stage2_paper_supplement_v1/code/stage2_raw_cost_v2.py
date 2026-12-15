"""Matched raw-image reference costs for the finite Stage2 control routes.

Saved policy material is validation-only. Every timed request decodes JPEG and
recomputes VLM, required visual features, candidate material and joint choice.
"""
from pathlib import Path
import argparse
import datetime
import json
import os
import socket
import subprocess
import sys
import time
import numpy as np
from s201_actual_matching_v1 import read,ref,save

ROOT=Path(__file__).resolve().parents[1];B16=ROOT.parent
X=B16.parent/'1106-il_v2_k32_cross_benchmark_evaluation'
sys.path[:0]=[str(B16/'frozen/train_v1'),str(X/'frozen/performance_v1'),'/mnt/workspace/compute-pool']


def atomic(path,value):
    path=Path(path);temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,allow_nan=False)+'\n');os.replace(temporary,path)


def prepare(name):
    baseline=read(B16/'resources/NEW_BASELINE.json')
    mode='ACTUAL';per_execution=False;count=33;base_sampling=False
    if name in ['S210_A_BASE','S211_A_SELECTED']:
        mode='A_BASE' if name=='S210_A_BASE' else 'A_SELECTED'
        entry=dict(name=name,config=baseline['config'],auxiliary=baseline['auxiliary'],scorer=baseline['scorer'],Base_only=mode=='A_BASE')
        grade=read(ROOT/'evaluation/S210_211_v1/formal/INPUTS.json')
        plans=np.load(grade['arrays']['trajectories'],mmap_mode='r')
        assert plans.shape==(115434,2,5,8,3)
        choices=np.load(ROOT/'cache/S210_211_A_direct/FROZEN_MAIN_CHOICES.npy')
        if mode=='A_BASE':choices=np.zeros_like(choices)
        source=ref(ROOT/'evaluation/S210_211_v1/formal/INPUTS.json')
        final_quality=ROOT/'accepted/S210_S211_A_DIRECT_V1.json'
    else:
        if name=='S201_ACTUAL_FIXED':cp=ROOT/'configs/S2_01_ACTUAL_FIXED.json'
        elif name=='S201_ACTUAL_NORMAL':
            cp=ROOT/'configs/S201_NORMAL.json';per_execution=True
        elif name.startswith('S202_BASE'):
            count=int(name.removeprefix('S202_BASE'));assert count in [2,4,8,16,33]
            cp=ROOT/f'configs/S202_BASE{count}_S20261027.json';per_execution=True;base_sampling=True
        elif name.startswith('S203_K1_W'):
            width=int(name.removeprefix('S203_K1_W'));assert width in [256,512]
            selection=read(ROOT/'resources/S203_DOSE_SELECTION_V1.json')
            cp=Path(next(row['config']['path'] for row in selection['selected'] if row['width']==width))
            mode='CONDITIONAL_K1';count=2
        else:
            assert name=='S212_G_PREFIX3';cp=ROOT/'configs/S212_G_PREFIX3.json';mode='G_PREFIX3'
        cfg=read(cp);run=Path(cfg['workflow_root'])/'scorers'/cfg['name']/'formal'
        selected=read(run/'COMPLETE.json')['main_epoch']
        entry=dict(name=name,config=ref(cp),scorer=ref(run/f'epoch{selected}/weights.pt'),
                   auxiliary=baseline['auxiliary'],Base_only=False)
        if mode=='CONDITIONAL_K1':
            entry['auxiliary']=ref(Path(cfg['workflow_root'])/'runs'/cfg['name']/'formal/epoch4/weights.pt')
        choices=np.full((115434,5),-1,np.int64)
        source_rows=[]
        for population in ['TRAIN','TUNE','TEST']:
            receipt=run/f'epoch{selected}/evaluation/{population}/COMPLETE.json'
            row=read(receipt);array=np.load(row['result']['path'])
            c=array['choice'];assert c.ndim==(2 if per_execution else 1)
            choices[array['indices']]=c if per_execution else c[:,None]
            source_rows.append(ref(receipt))
        assert np.all((choices>=0)&(choices<count))
        feedback=read(cfg['feedback']);plans=np.load(feedback['arrays']['trajectories'],mmap_mode='r')
        assert plans.shape==(115434,count,5,8,3)
        source=dict(feedback=ref(cfg['feedback']),choice_sources=source_rows)
        final_quality=ROOT/'accepted'/('S2_01_ACTUAL_FIXED_V1.json' if name=='S201_ACTUAL_FIXED' else cfg['name']+'.json')
    protocol=read(X/'deployment_final_v2/PROTOCOL.json')
    ids=np.array([case['index'] for case in protocol['cases']]);assert len(ids)==160
    wanted=np.repeat(choices[ids,None],5,axis=1) if choices.ndim==1 else choices[ids]
    if mode in ['A_BASE','A_SELECTED']:
        reference=np.array(plans[ids,0 if mode=='A_BASE' else 1])
    else:reference=np.stack([plans[int(i),wanted[j,n],n] for j,i in enumerate(ids) for n in range(5)]).reshape(160,5,8,3)
    assert reference.shape==(160,5,8,3) and wanted.shape==(160,5)
    out=ROOT/'deployment'/name;out.mkdir(parents=True,exist_ok=False)
    validation=out/'REFERENCE_ONLY_NOT_TIMING_INPUT.npz'
    np.savez(validation,indices=ids,choice=wanted,trajectory=reference)
    protocol.update(status='FROZEN_B16_STAGE2_RAW_REFERENCE_PROTOCOL',entries=[entry],
        name=name,mode=mode,per_execution_selection=per_execution,candidate_count=1 if mode=='A_BASE' else count,
        Base_sampling=base_sampling,primary_card=0,independent_replicas=16,
        source=source,reference_validation=ref(validation),source_main=ref(B16/'resources/NEW_BASELINE.json'),
        final_ordinary_quality_acceptance=str(final_quality),
        raw_JPEG_decode_every_request=True,cached_features_never_timing_inputs=True,
        boundary='raw current-front JPEG bytes and vehicle state available -> actual output trajectory on host; disk read and prefetch wait separate',
        S212_native_prefix_reuse_enabled=mode=='G_PREFIX3')
    save(out/'PROTOCOL.json',protocol);print('STAGE2_RAW_PROTOCOL_FROZEN',name,flush=True)


def make_runtime(protocol):
    from actual_runtime_DSW_v1 import setup
    setup()
    import b13_common
    b13_common.TASKROOT=ROOT
    # This selected-K1 version has not yet been submitted. Keep compiler and
    # temporary files private to its actual host/device, without changing the
    # already-frozen six-control v1 workers.
    b13_common.environment('stage2_K1_raw/'+protocol['name']+'/'+socket.gethostname()+'/'+os.environ.get('S2_RAW_DEVICE','DSW'),'drivor')
    # setup() intentionally puts the DrivoR navsim before the older planner
    # package; changing that order after setup would silently break imports.
    if protocol['mode']=='CONDITIONAL_K1':
        from conditional_K1_runtime_v1 import Runtime
        return Runtime(protocol['entries'][0])
    if protocol['mode']=='ACTUAL':
        from actual_candidate_runtime_v1 import Runtime
        return Runtime(protocol['entries'][0],base_sampling=protocol['Base_sampling'],
                       count=protocol['candidate_count'],per_execution=protocol['per_execution_selection'])
    from preview_action_runtime_v1 import Runtime
    return Runtime(protocol['entries'][0],protocol['mode'],reuse_native_prefix=True)


def worker(args):
    import torch
    assert torch.cuda.device_count()==1
    if args.scope=='DSW':assert socket.gethostname().startswith('dsw-')
    protocol=read(ROOT/f'deployment/{args.name}/PROTOCOL.json')
    runtime=make_runtime(protocol)
    from actual_candidate_runtime_v1 import payload
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    out=ROOT/f'deployment/{args.name}/card{args.card:02d}/{args.scope}/{args.name}'
    out.mkdir(parents=True,exist_ok=False)
    cases={int(case['index']):case for case in protocol['cases']}
    references=np.load(protocol['reference_validation']['path'])
    where={int(index):j for j,index in enumerate(references['indices'])}
    indices=protocol['main_indices'] if args.scope=='formal' else protocol['main_indices'][:2]
    variant='affine' if protocol['mode'] in ['A_BASE','A_SELECTED'] else 'fast_cached'
    checks=[];trajectories=[];expected=[];choices=[]
    try:
        for i in indices:
            actual=[];picked=[];position=where[int(i)]
            for noise in range(5):
                result=runtime.run(payload(cases[i]),variant=variant,output_noise=noise)
                assert result['choice']==int(references['choice'][position,noise]),(i,noise,result['choice'],references['choice'][position,noise])
                value=np.asarray(result['trajectory'],np.float32)
                error=float(abs(value-references['trajectory'][position,noise]).max())
                assert error<2e-4,(i,noise,error)
                actual.append(value);picked.append(result['choice'])
            actual=np.stack(actual);reference=references['trajectory'][position]
            checks.append(dict(index=i,maximum_trajectory_error=float(abs(actual-reference).max()),choice_exact_all5=True))
            trajectories.append(actual);expected.append(reference);choices.append(picked)
            atomic(out/'VALIDATION_LIVE.json',dict(done=len(checks),total=len(indices)))
        artifact=out/'VALIDATION_TRAJECTORIES.npz'
        np.savez(artifact,indices=np.asarray(indices),choices=np.asarray(choices),
                 trajectories=np.asarray(trajectories),reference=np.asarray(expected))
        validation=ref(artifact)
        if args.scope!='formal':
            save(out/'COMPLETE.json',dict(status='PASS_B16_STAGE2_RAW_FUNCTIONAL_GATE',scope=args.scope,
                checks=checks,validation=validation,entry=protocol['entries'][0],not_latency_result=True,
                physical_device=os.getenv('S2_RAW_DEVICE','DSW')))
            print('STAGE2_RAW_FUNCTIONAL_PASS',args.name,args.scope,args.card,flush=True);return
        warm=[]
        for j in range(32):
            result=runtime.run(payload(cases[protocol['warm_indices'][j%16]]),variant=variant)
            warm.append(result['end_to_end_ms'])
        timings=[]
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(1) as loader:
            for repetition in range(5):
                order=np.random.default_rng(2026111380+repetition).permutation(indices).tolist()
                future=loader.submit(payload,cases[order[0]])
                for j,i in enumerate(order):
                    before=time.perf_counter();raw=future.result();waiting=1000*(time.perf_counter()-before)
                    if j+1<len(order):future=loader.submit(payload,cases[order[j+1]])
                    row=runtime.run(raw,variant=variant)
                    position=where[int(i)]
                    assert row['choice']==int(references['choice'][position,0])
                    assert float(abs(np.asarray(row['trajectory'])-references['trajectory'][position,0]).max())<2e-4
                    row.update(repetition=repetition,input_wait_ms=waiting);timings.append(row)
                    if len(timings)%16==0:atomic(out/'LIVE.json',dict(done=len(timings),total=640))
        timing=out/'TIMINGS.json';save(timing,dict(rows=timings))
        save(out/'COMPLETE.json',dict(status='COMPLETE_B13_RAW_DEPLOYMENT_AWAIT_TRUE_SCORE_AUDIT',
            entry=protocol['entries'][0],protocol=ref(ROOT/f'deployment/{args.name}/PROTOCOL.json'),
            scenes=128,repetitions=5,requests=640,variant=variant,checks=checks,
            validation=validation,timings=ref(timing),warmup_requests=32,warmup_ms=warm,
            hardware=dict(device=torch.cuda.get_device_name(0),pod=socket.gethostname(),
                          memory_bytes=torch.cuda.get_device_properties(0).total_memory,torch=torch.__version__),
            raw_JPEG_decode_every_request=True,feature_cache_input=False,only_current_front=True,
            physical_device=os.getenv('S2_RAW_DEVICE'),
            all_candidates_jointly_scored=protocol['mode']!='A_BASE',
            proxy_not_original_G_prefix=True,original_G_prefix_reuse_only=protocol['mode']=='G_PREFIX3'))
        print('STAGE2_RAW_FORMAL_COMPLETE',args.name,args.card,flush=True)
    finally:runtime.pool.shutdown(wait=True)


def launch(args):
    from poollib.monitor import progress
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');cpus=sorted(os.sched_getaffinity(0))
    assert len(devices)==16 and len(cpus)>=128 and args.scope in ['REAL16','formal']
    root=ROOT/f'deployment/{args.name}';dsw=read(root/f'card00/DSW/{args.name}/COMPLETE.json')
    assert dsw['status']=='PASS_B16_STAGE2_RAW_FUNCTIONAL_GATE'
    logs=root/f'launcher_{args.scope}';logs.mkdir(parents=True,exist_ok=False);jobs=[]
    try:
        for rank,device in enumerate(devices):
            log=(logs/f'card{rank:02d}.log').open('x');owned=cpus[rank*8:(rank+1)*8]
            def pin(ids=owned):os.sched_setaffinity(0,ids)
            command=[sys.executable,'-u','-B',Path(__file__),'worker','--name',args.name,
                     '--scope',args.scope,'--card',str(rank)]
            child=subprocess.Popen(command,env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,
                S2_RAW_DEVICE=device,PYTHONDONTWRITEBYTECODE='1'),preexec_fn=pin,stdout=log,stderr=subprocess.STDOUT)
            jobs.append((child,log,rank))
        while any(child.poll() is None for child,_,_ in jobs):
            failures=[(rank,child.returncode) for child,_,rank in jobs if child.poll() not in [None,0]]
            if failures:raise RuntimeError(failures)
            total=16*(640 if args.scope=='formal' else 2);done=0
            for _,_,rank in jobs:
                folder=root/f'card{rank:02d}/{args.scope}/{args.name}'
                if (folder/'COMPLETE.json').exists():done+=640 if args.scope=='formal' else 2
                elif (folder/('LIVE.json' if args.scope=='formal' else 'VALIDATION_LIVE.json')).exists():
                    done+=read(folder/('LIVE.json' if args.scope=='formal' else 'VALIDATION_LIVE.json'))['done']
            progress(done,total,args.name+'_raw_'+args.scope);time.sleep(15)
        assert all(child.returncode==0 for child,_,_ in jobs)
        if args.scope=='REAL16':
            records=[read(root/f'card{rank:02d}/REAL16/{args.name}/COMPLETE.json') for rank in range(16)]
            assert len({row['physical_device'] for row in records})==16
        save(logs/'COMPLETE.json',dict(status='PASS_B16_STAGE2_RAW_16_SINGLE_CARD_REPLICAS',
            scope=args.scope,replicas=16,primary_card=0))
        progress(total,total,args.name+'_raw_'+args.scope)
    finally:
        for child,_,_ in jobs:
            if child.poll() is None:child.terminate()
        for child,log,_ in jobs:
            try:child.wait(timeout=30)
            except subprocess.TimeoutExpired:child.kill();child.wait()
            log.close()


def metric_initializer():
    import b13_common
    b13_common.TASKROOT=ROOT;b13_common.environment('stage2_raw_true_metric/'+str(os.getpid()),'v2')
    from b13_v2_metric import initialize,score
    initialize()
    global metric_score,metric_cases
    metric_score=score
    metric_cases=read(b13_common.ROOT/'stage4_v2/full_feedback/v1/CASES.json')['cases']


def metric_case(item):
    index,actual,reference=item
    records=[dict(arm=label,noise=n,trajectory=values[n].tolist())
             for label,values in [('actual',actual),('reference',reference)] for n in range(5)]
    measured=metric_score(dict(case=metric_cases[int(index)],records=records))
    lookup={(row['arm'],row['noise']):row for row in measured};errors=[]
    for n in range(5):
        a,b=lookup['actual',n],lookup['reference',n]
        for key in ['conditional_ePDMS','outgoing_EC_score_change','selection_objective']:
            errors.append(abs(a[key]-b[key]))
        for key in ['no_at_fault_collisions','drivable_area_compliance']:
            assert a['components'][key]==b['components'][key],(index,n,key)
    error=max(errors);assert error<.001,(index,error)
    return dict(index=int(index),maximum_ePDMS_error=error)


def audit(args):
    import concurrent.futures
    import multiprocessing
    from poollib.monitor import progress
    root=ROOT/f'deployment/{args.name}';protocol=read(root/'PROTOCOL.json')
    quality=Path(protocol['final_ordinary_quality_acceptance']);assert read(quality)['status'].startswith('PASS')
    folder=root/f'card00/formal/{args.name}';done=read(folder/'COMPLETE.json')
    array=np.load(done['validation']['path']);rows=[]
    with concurrent.futures.ProcessPoolExecutor(12,mp_context=multiprocessing.get_context('spawn'),
                                               initializer=metric_initializer) as pool:
        items=list(zip(array['indices'],array['trajectories'],array['reference']))
        for i,row in enumerate(pool.map(metric_case,items,chunksize=1)):
            rows.append(row);progress(i+1,128,args.name+'_true_v2_consistency')
    maximum=max(row['maximum_ePDMS_error'] for row in rows)
    save(folder/'ACCEPTANCE.json',dict(status='PASS_B13_RAW_END_TO_END_AND_TRUE_EPDMS',scenes=128,
        rows=rows,maximum_ePDMS_error=maximum,maximum_PDMS_error=maximum,
        latency=ref(folder/'COMPLETE.json'),source_images_not_features=True,
        conditional_actual_vs_reference_only=True,not_a_new_full_population_policy_score=True))
    sys.path.insert(0,str(B16.parent/'1102-repair_framework_consolidation_batch13/code'))
    from b13_deployment_summary import summarize
    record,_=summarize(folder);replicas=[]
    for rank in range(16):
        path=root/f'card{rank:02d}/formal/{args.name}/COMPLETE.json';value=read(path)
        timing=read(value['timings']['path'])['rows'];assert len(timing)==640
        assert value['raw_JPEG_decode_every_request'] and not value['feature_cache_input']
        assert len(value['checks'])==128 and all(row['choice_exact_all5'] for row in value['checks'])
        totals=np.array([row['end_to_end_ms'] for row in timing])
        replicas.append(dict(card=rank,P50_ms=float(np.median(totals)),P95_ms=float(np.quantile(totals,.95)),
            hardware=value['hardware'],source=ref(path)))
    assert len({row['hardware']['device'] for row in replicas})==1
    reference=read(X/'deployment_final_v2/ACCEPTANCE.json');base=reference['records'][0];main=reference['records'][1]
    assert record['hardware']['device']==base['hardware']['device']
    record.update(P50_difference_vs_Base_ms=record['latency_ms']['P50']-base['latency_ms']['P50'],
        P50_factor_vs_Base=record['latency_ms']['P50']/base['latency_ms']['P50'],
        P50_difference_vs_new_main_ms=record['latency_ms']['P50']-main['latency_ms']['P50'])
    save(root/'ACCEPTANCE.json',dict(status='PASS_B16_STAGE2_RAW_E2E_REFERENCE_COST_AND_TRUE_V2',
        record=record,replicas=replicas,protocol=ref(root/'PROTOCOL.json'),
        scientific_quality=ref(quality),primary_card_predeclared=0,all16_replicas_retained=True,
        same_main_reference=ref(X/'deployment_final_v2/ACCEPTANCE.json'),
        raw_image_and_vehicle_inputs=True,timed_noise='S0, five repetitions; validation covers S0-S4',
        component_times_must_not_be_summed=True,learned_A_never_original_G_prefix=True,
        native_G_prefix_reuse=protocol['mode']=='G_PREFIX3'))
    print('STAGE2_RAW_TRUE_V2_AND_REFERENCE_COST_ACCEPTED',args.name,record['latency_ms'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','worker','launch','audit'])
    parser.add_argument('--name',required=True);parser.add_argument('--scope',default='formal')
    parser.add_argument('--card',type=int,default=0);args=parser.parse_args()
    prepare(args.name) if args.action=='prepare' else globals()[args.action](args)
