"""Complete deployment evidence for the two conditional full-SFT controls.

Choose the C1 representative only from frozen full TUNE results. Measure a new
representative on sixteen independent single cards if it changed; otherwise
reuse the already measured representative with explicit raw-image spot checks.
"""
from vp_common_v2 import *
import argparse,subprocess

FOLDER=ROOT/'deployment_conditional_v1'

def selected_source(exp):
    assert read(ROOT/'acceptance'/f'{exp}_FULL_V1.json')['status']=='PASS_VLM_POSTTRAINING_FULL_SELECTED_MODEL'
    choice=read(ROOT/'selection'/exp/'BEST_TUNE.json');assert choice['status']=='COMPLETE_TUNE_SELECTED'
    return ROOT/'runs'/exp/'formal'/f"segment{choice['best']['segment']:02d}/COMPLETE.json"

def dsw_watch():
    completed={}
    while len(completed)<2:
        for exp in ['S244','S245']:
            if exp in completed or not (ROOT/'acceptance'/f'{exp}_FULL_V1.json').exists():continue
            source=selected_source(exp);p=ROOT/'deployment_v4'/exp/'DSW/card00/COMPLETE.json'
            if not p.exists():
                log=FOLDER/'DSW'/f'{exp}.log';log.parent.mkdir(parents=True,exist_ok=True)
                print('CONDITIONAL_DEPLOYMENT_DSW_STARTED',exp,flush=True)
                with log.open('x') as stream:
                    result=subprocess.run([sys.executable,'-u','-B',str(Path(__file__).with_name('vp_deployment_v4.py')),'dsw','--experiment',exp,'--source',str(source),'--scope','DSW'],
                        stdout=stream,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',PYTHONDONTWRITEBYTECODE='1'))
                assert result.returncode==0,(exp,result.returncode,str(log))
            d=read(p);assert d['status']=='PASS_VLM_ORIGINAL_IMAGE_DEPLOYMENT_DSW' and d['source']==ref(source)
            assert len(d['validation'])==2 and all(len(x['per_noise_errors'])==5 and max(x['per_noise_errors'])==0 for x in d['validation'])
            completed[exp]=ref(p);print('CONDITIONAL_DEPLOYMENT_DSW_ACCEPTED',exp,flush=True)
        save(ROOT/'resources/conditional_deployment_watch_v1/LIVE.json',dict(status='WAITING_FOR_OWN_SELECTED_CALIBRATION_WEIGHTS',time=stamp(),pid=os.getpid(),completed=completed),replace=True)
        if len(completed)<2:time.sleep(60)
    save(ROOT/'acceptance/CONDITIONAL_DEPLOYMENT_DSW_V1.json',dict(status='PASS_CONDITIONAL_SELECTED_RAW_IMAGE_DEPLOYMENT_SPOT_CHECKS',rows=completed,
        no_feature_cache_as_input=True,all_five_noises_exact=True,not_latency_measurements=True,time=stamp()))

def plan():
    rows=[]
    for exp in ['S240','S241','S244','S245']:
        d=read(ROOT/'acceptance'/f'{exp}_FULL_V1.json');cfg=read(ROOT/'configs'/f'{exp}.json')
        assert cfg['language_scope']=='FULL' and cfg['kind']=='SFT' and not cfg['joint_head']
        rows.append(dict(experiment=exp,TUNE=d['populations']['TUNE']['ePDMS'],source=ref(selected_source(exp))))
    chosen=max(rows,key=lambda x:(x['TUNE'],-int(x['experiment'][1:])))
    save(FOLDER/'SELECTION.json',dict(status='FROZEN_C1_DEPLOYMENT_REPRESENTATIVE_BY_FULL_TUNE',rows=rows,chosen=chosen,TEST_not_read=True,primary_card_if_measured=0,time=stamp()))
    if chosen['experiment'] in ['S240','S241']:merge()
    else:
        from vp_dispatch_v2 import submit
        ident=submit('b16_vlm_conditional_raw_deployment_v1','vp_deployment_conditional_v1.py',['pool'],16,128,512,
            requirements=[(ROOT/'acceptance/CONDITIONAL_DEPLOYMENT_DSW_V1.json','PASS_CONDITIONAL_SELECTED_RAW_IMAGE_DEPLOYMENT_SPOT_CHECKS')])
        print('CONDITIONAL_DEPLOYMENT_MEASUREMENT_QUEUED',ident,chosen['experiment'],flush=True)

def pool():
    choice=read(FOLDER/'SELECTION.json');exp=choice['chosen']['experiment'];assert exp in ['S244','S245']
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');cpus=sorted(os.sched_getaffinity(0));assert len(devices)==16 and len(cpus)>=128
    folder=FOLDER/'public16_progressfix_v2';folder.mkdir(parents=True,exist_ok=True);children=[]
    save(folder/'PROTOCOL.json',dict(status='FROZEN_C1_CONDITIONAL_DEPLOYMENT_16_SINGLE_CARD_REPLICAS',selection=ref(FOLDER/'SELECTION.json'),primary_card=0,
        independent_cards=16,scenes=128,repetitions=5,CPU_cores_per_card=8,no_fastest_replica_selection=True))
    for rank,device in enumerate(devices):
        log=(folder/f'card{rank:02d}.log').open('x')
        command=['taskset','-c',','.join(map(str,cpus[rank*8:(rank+1)*8])),sys.executable,'-u','-B',str(Path(__file__).with_name('vp_deployment_v4.py')),
            'worker','--experiment',exp,'--scope','formal_progressfix_v1','--rank',str(rank)]
        children.append((subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=dict({k:v for k,v in os.environ.items() if k!='COMPUTE_POOL_RUN_DIR'},CUDA_VISIBLE_DEVICES=device)),log))
    while any(child.poll() is None for child,_ in children):
        done=sum((ROOT/'deployment_v4'/exp/'formal_progressfix_v1'/f'card{rank:02d}/COMPLETE.json').exists() for rank in range(16))
        progress(done,16,'selected_C1_conditional_raw_deployment');time.sleep(15)
    errors=[]
    for rank,(child,log) in enumerate(children):
        code=child.wait();log.close()
        if code:errors.append(dict(rank=rank,returncode=code))
    assert not errors,errors
    merge()

def merge():
    import numpy as np
    old=read(ROOT/'acceptance/VLM_DEPLOYMENT_V2.json');choice=read(FOLDER/'SELECTION.json');exp=choice['chosen']['experiment']
    spot=read(ROOT/'acceptance/CONDITIONAL_DEPLOYMENT_DSW_V1.json');assert len(spot['rows'])==2
    replicas=[]
    if exp in ['S244','S245']:
        for rank in range(16):
            p=ROOT/'deployment_v4'/exp/'formal_progressfix_v1'/f'card{rank:02d}/COMPLETE.json';d=read(p)
            assert d['status']=='PASS_UPDATED_VLM_RAW_DEPLOYMENT_REFERENCE' and d['scenes']==128 and d['requests']==640
            assert d['original_JPEG_decode_every_request'] and d['no_cached_features_or_trajectories_as_input'] and d['obsolete_training_master_references_removed']
            assert len(d['validation'])==128 and all(max(x['per_noise_errors'])==0 and len(x['per_noise_errors'])==5 for x in d['validation'])
            times=np.asarray([x['end_to_end_ms'] for x in read(d['timings']['path'])['records']]);assert len(times)==640 and np.isfinite(times).all() and (times>0).all()
            assert abs(float(np.median(times))-d['summary']['P50_ms'])<1e-9 and abs(float(np.quantile(times,.95))-d['summary']['P95_ms'])<1e-9
            replicas.append(dict(rank=rank,source=ref(p),**d['summary']))
        primary=dict(measured_experiment=exp,**replicas[0])
    else:
        primary=next(row for row in old['rows'] if row['experiment']==exp and row['measured_experiment']==exp)
    rows=list(old['rows']);assert len(rows)==18
    for added in ['S244','S245']:
        rows.append(dict(experiment=added,measured_experiment=primary['measured_experiment'],P50_ms=primary['P50_ms'],P95_ms=primary['P95_ms'],
            peak_allocated_GiB=primary['peak_allocated_GiB'],source=primary['source'],actual_weight_spot_check=spot['rows'][added],
            reuse_for='directly measured final TUNE-selected C1 weight' if added==primary['measured_experiment'] else 'same full-language native-G5 execution graph; actual raw-image five-noise spot checks passed; latency explicitly reused'))
    assert {x['experiment'] for x in rows}=={f'S{i}' for i in range(226,246)}
    save(ROOT/'acceptance/VLM_DEPLOYMENT_V3.json',dict(status='PASS_VLM_SELECTED_ORIGINAL_IMAGE_DEPLOYMENT_AND_REUSE',rows=rows,earlier_measurements=ref(ROOT/'acceptance/VLM_DEPLOYMENT_V2.json'),
        conditional_representative=choice,conditional_replicas=replicas,raw_image_spot_checks=ref(ROOT/'acceptance/CONDITIONAL_DEPLOYMENT_DSW_V1.json'),
        measured_representatives_chosen_by_TUNE=True,all_replica_results_retained=True,primary_card_predeclared_not_fastest=True,no_model_or_score_changes=True,time=stamp()))
    print('CONDITIONAL_DEPLOYMENT_ALL20_ACCEPTED',exp,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['dsw_watch','plan','pool','merge']);a=p.parse_args();globals()[a.mode]()
