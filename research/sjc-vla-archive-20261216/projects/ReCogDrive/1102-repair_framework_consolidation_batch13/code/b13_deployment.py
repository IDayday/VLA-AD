"""Final representative raw-image reference latency; cached inputs are verification only."""
from b13_common import *
import argparse
BASE=ROOT/'stage7_deployment'


def prepare():
    check_code()
    source=W/'1101-repair_selection_integration_batch11/stage6/deployment/PROTOCOL.json';old=read(source);cases=[]
    for row in old['cases']:
        c=dict(row,images=row['images'][:1]);assert Path(c['images'][0]).is_file();cases.append(c)
    main=read(ROOT/'stage2_strength/MAIN_METHOD_SELECTION.json')['representative'];common=dict(config=main['config'],auxiliary=main['auxiliary'],scorer=main['scorer'],source_selection=ref(ROOT/'stage2_strength/MAIN_METHOD_SELECTION.json'),selected_by='complete TUNE; representative seed28, no TEST best selection')
    entries=[dict(common,name='RL_BASE',Base_only=True),dict(common,name='RL_CORE_K8_L15',Base_only=False)]
    assert len(old['main_indices'])==128
    atomic(BASE/'PROTOCOL.json',dict(status='FROZEN_B13_RAW_DEPLOYMENT_PROTOCOL',time=stamp(),cases=cases,main_indices=old['main_indices'],warm_indices=old['warm_indices'],pilot_indices=old['pilot_indices'],repetitions=5,entries=entries,source_panel=ref(source),only_current_front=True,group_quotas=old.get('group_quotas'),timing_boundary='raw front JPEG bytes and current/historical vehicle states available -> chosen original-G trajectory on host; disk reads separately, every request decoded',same_input_panel=True),True)
    print('DEPLOYMENT_PROTOCOL_READY',len(entries),flush=True)


def setup(label):
    environment('deployment/'+label)
    # Same established mixed runtime imports; cache/environment remain batch13-private.
    sys.path[:0]=['/mnt/yehr_workspace/DrivoR','/mnt/yehr_workspace/DrivoR/nuplan-devkit',str(B1/'code/upstream'),str(B1/'deps'),str(B1/'code')]


def benchmark(a):
    completed=BASE/a.scope/a.name/'COMPLETE.json'
    if completed.exists():
        assert read(completed)['status'] in ['PASS_B13_RAW_DEPLOYMENT_DSW','COMPLETE_B13_RAW_DEPLOYMENT_AWAIT_TRUE_SCORE_AUDIT']
        return
    setup(a.name+'/'+a.scope);check_code();import torch,numpy as np
    from b13_deployment_runtime import Runtime,payload
    from b13_v1_core import Data
    from b11_e2e_runtime import noise,chain
    assert torch.cuda.device_count()==1;torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    protocol=read(BASE/'PROTOCOL.json');entry=next(r for r in protocol['entries'] if r['name']==a.name);cfg=read(entry['config']['path']);out=BASE/a.scope/a.name;out.mkdir(parents=True,exist_ok=True);cases={r['index']:r for r in protocol['cases']};runtime=Runtime(entry);data=Data(cfg)
    wf=Path(cfg.get('workflow_root',ROOT/'stage1_workflow'));completed=read(wf/'scorers'/cfg['name']/'formal/COMPLETE.json');receipt=wf/'scorers'/cfg['name']/f'formal/epoch{completed["main_epoch"]}/evaluation/TEST/COMPLETE.json';scores=np.load(read(receipt)['result']['path']);gold_scores={int(i):s for i,s in zip(scores['indices'],scores['scores'])}
    teacher=read(cfg['behavior_teacher']);plan_path=cfg.get('trajectory_path',teacher.get('trajectory_path',teacher.get('arrays',{}).get('trajectories')));assert plan_path;gold_plans=np.load(plan_path,mmap_mode='r');variants=getattr(a,'variants',['serial','batch_kv_overlap']);pilots=[];references={}
    for variant in variants:
        for i in protocol['warm_indices'][:4]:runtime.run(payload(cases[i]),variant)
        rows=[];valid=True
        for i in protocol['pilot_indices'][:8]:
            r=runtime.run(payload(cases[i]),variant)
            if variant=='serial':references[i]=r
            refrow=references[i];valid=valid and r['choice']==refrow['choice'] and float(abs(np.array(r['trajectory'])-refrow['trajectory']).max())<2e-4;rows.append(r)
        pilots.append(dict(variant=variant,valid=valid,P50_ms=float(np.median([r['end_to_end_ms'] for r in rows]))))
    assert any(p['valid'] for p in pilots);chosen=min([p for p in pilots if p['valid']],key=lambda p:p['P50_ms'])['variant'];checks=[];plans=[];indices=protocol['main_indices'][:2] if a.scope=='DSW' else protocol['main_indices']
    for i in indices:
        r=runtime.run(payload(cases[i]),chosen,keep=True);actual=runtime.last;reference=data.batch([i]);choice=0 if runtime.base else int(gold_scores[i].argmax())
        zerr=float((actual['z']-reference['z']).abs().max());auxerr=float((actual['aux']-reference['aux']).abs().max());assert zerr<5e-5 and auxerr==0 and r['choice']==choice,(i,zerr,auxerr,r['choice'],choice)
        if not runtime.base:
            multiplier=float(cfg.get('delta_multiplier',1.));derr=float((actual['delta']-reference['delta']).abs().max());serr=float(abs(actual['scores'][0].numpy()-gold_scores[i]).max());assert derr<2e-5 and serr<getattr(a,'internal_score_tolerance',5e-4),(i,derr,serr)
        else:derr=serr=0.
        result=[np.array(r['trajectory'],np.float32)]
        with torch.no_grad():
            branch=actual['edited'][choice:choice+1].cuda();aux=actual['aux'].cuda()
            for n in range(1,5):p,_=chain(runtime.head,branch,aux,noise(cases[i]['token'],n),runtime.head_cache,chosen!='serial');result.append(p[0].cpu().numpy())
        result=np.stack(result);error=float(abs(result-gold_plans[i,choice]).max());assert error<2e-4,(i,error)
        checks.append(dict(index=i,choice=choice,z_error=zerr,aux_error=auxerr,delta_error=derr,score_error=serr,trajectory_error=error));plans.append(result);runtime.last=None
        atomic(out/'VALIDATION_LIVE.json',dict(time=stamp(),done=len(checks),total=len(indices)))
    validation=npz(out/'VALIDATION_TRAJECTORIES.npz',indices=np.array(indices),choices=np.array([r['choice'] for r in checks]),trajectories=np.array(plans),reference=np.array([gold_plans[i,r['choice']] for i,r in zip(indices,checks)]))
    if a.scope=='DSW':
        atomic(out/'COMPLETE.json',dict(status='PASS_B13_RAW_DEPLOYMENT_DSW',time=stamp(),entry=entry,checks=checks,validation=validation,pilots=pilots,variant=chosen,not_latency_result=True),True);print('B13_DEPLOYMENT_DSW_PASS',a.name,flush=True);return
    torch.cuda.empty_cache();warm=[runtime.run(payload(cases[protocol['warm_indices'][j%16]]),chosen)['end_to_end_ms'] for j in range(32)];timings=[];lookup={r['index']:r for r in checks}
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(1) as loader:
        for rep in range(protocol['repetitions']):
            ordered=np.random.default_rng(2026111380+rep).permutation(indices).tolist();future=loader.submit(payload,cases[ordered[0]])
            for j,i in enumerate(ordered):
                t=time.perf_counter();raw=future.result();wait_ms=1000*(time.perf_counter()-t)
                if j+1<len(ordered):future=loader.submit(payload,cases[ordered[j+1]])
                r=runtime.run(raw,chosen);assert r['choice']==lookup[i]['choice'] and float(abs(np.array(r['trajectory'])-gold_plans[i,r['choice'],0]).max())<2e-4
                r.update(repetition=rep,input_wait_ms=wait_ms);timings.append(r)
                if (j+1)%16==0:atomic(out/'LIVE.json',dict(time=stamp(),done=len(timings),total=128*protocol['repetitions']))
    result=out/'TIMINGS.json';atomic(result,dict(status='COMPLETE_B13_RAW_TIMINGS',time=stamp(),rows=timings),True)
    atomic(out/'COMPLETE.json',dict(status='COMPLETE_B13_RAW_DEPLOYMENT_AWAIT_TRUE_SCORE_AUDIT',time=stamp(),entry=entry,protocol=ref(BASE/'PROTOCOL.json'),scenes=128,repetitions=protocol['repetitions'],requests=len(timings),variant=chosen,pilots=pilots,checks=checks,validation=validation,timings=ref(result),hardware=dict(device=torch.cuda.get_device_name(0),pod=os.getenv('HOSTNAME'),memory_bytes=torch.cuda.get_device_properties(0).total_memory,torch=torch.__version__),warmup_requests=32,warmup_ms=warm,raw_JPEG_decode_every_request=True,feature_cache_input=False,only_current_front=True,all_candidates_jointly_scored=not runtime.base,proxy_not_original_G_prefix=True),True)
    print('B13_RAW_DEPLOYMENT_TIMING_COMPLETE',a.name,flush=True)


def true_scores(a):
    environment('deployment_true_score/'+a.name);check_code();import numpy as np
    from b13_strength_collect import score_init,score
    protocol=read(BASE/'PROTOCOL.json');d=read(BASE/'formal'/a.name/'COMPLETE.json');z=np.load(d['validation']['path']);meta=read(NV/'resources/DATA.json');score_init();maximum=0.;rows=[]
    for j,i in enumerate(z['indices']):
        i=int(i);c=meta['rows'][i];metric=c['metric_cache'];old='/mnt/sjc_workspace/ReCogDrive/'
        if metric.startswith(old):metric=str(W/metric[len(old):])
        records=[dict(arm=label,seed_index=n,trajectory=z[key][j,n].tolist()) for label,key in [('actual','trajectories'),('reference','reference')] for n in range(5)]
        measured=score(dict(token=c['token'],metric_cache=metric,metric_sha256=sha(metric),scoring=read(B1/'configs/repair_final_baseline.json')['scoring'],records=records));values={(r['arm'],r['seed_index']):r['score'] for r in measured}
        errors=[abs(values['actual',n]['score']-values['reference',n]['score'])*100 for n in range(5)];maximum=max(maximum,max(errors));assert max(errors)<.001
        for n in range(5):
            for key in ['no_at_fault_collisions','drivable_area_compliance']:assert values['actual',n][key]==values['reference',n][key]
        rows.append(dict(index=i,maximum_PDMS_error=max(errors)))
    atomic(BASE/'formal'/a.name/'ACCEPTANCE.json',dict(status='PASS_B13_RAW_END_TO_END_AND_TRUE_PDMS',time=stamp(),scenes=len(rows),rows=rows,maximum_PDMS_error=maximum,latency=ref(BASE/'formal'/a.name/'COMPLETE.json'),source_images_not_features=True),True);print('RAW_DEPLOYMENT_REAL_PDMS_ACCEPTED',a.name,maximum,flush=True)


def dispatch():
    check_code();code=Path(__file__).parent;tasks=[]
    for entry in read(BASE/'PROTOCOL.json')['entries']:
        name=entry['name'];tasks.append(submit('b13_r081_deployment_'+name+'_DSW',code/'b13_deployment.py',['benchmark','--name',name,'--scope','DSW'],gpu=1,cpu=12,needs=[need(BASE/'PROTOCOL.json','FROZEN_B13_RAW_DEPLOYMENT_PROTOCOL')],priority=64));tasks.append(submit('b13_r081_deployment_'+name+'_timing',code/'b13_deployment.py',['benchmark','--name',name],gpu=1,cpu=16,needs=[need(BASE/'DSW'/name/'COMPLETE.json','PASS_B13_RAW_DEPLOYMENT_DSW')],priority=65));tasks.append(submit('b13_r081_deployment_'+name+'_score_audit',code/'b13_deployment.py',['true_scores','--name',name],cpu=16,needs=[need(BASE/'formal'/name/'COMPLETE.json','COMPLETE_B13_RAW_DEPLOYMENT_AWAIT_TRUE_SCORE_AUDIT')],priority=63))
    atomic(ROOT/'resources/submissions/r081_deployment.json',dict(time=stamp(),tasks=tasks,scope='Planned S7 raw-image128scene reference latency of originalRLBase and frozen official core representative; no engineering search beyond2establishedvariants'),True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','benchmark','true_scores','dispatch']);p.add_argument('--name',default='RL_CORE_K8_L15');p.add_argument('--scope',default='formal');a=p.parse_args();{'prepare':prepare,'benchmark':lambda:benchmark(a),'true_scores':lambda:true_scores(a),'dispatch':dispatch}[a.action]()
