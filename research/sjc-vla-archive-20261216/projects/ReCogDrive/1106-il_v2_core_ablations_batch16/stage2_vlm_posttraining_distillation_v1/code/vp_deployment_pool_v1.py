"""Sixteen independent single-card raw-image benchmark replicas, public pool only."""
from vp_common_v2 import *
import argparse,subprocess

FAMILIES=['P1','P2','P3','P4','D1_H','D2_T','D3_HT','C1','C2']

def representatives():
    entries=[]
    for number in range(226,244):
        exp=f'S{number}';cfg=read(ROOT/'configs'/f'{exp}.json')
        proof=ROOT/'acceptance'/f'{exp}_FULL_V1.json';d=read(proof)
        assert d['status']=='PASS_VLM_POSTTRAINING_FULL_SELECTED_MODEL'
        entries.append(dict(experiment=exp,family=cfg['family'],TUNE=d['populations']['TUNE']['ePDMS'],acceptance=ref(proof)))
    chosen=[max([x for x in entries if x['family']==family],key=lambda x:(x['TUNE'],-int(x['experiment'][1:]))) for family in FAMILIES]
    return entries,chosen

def pool():
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16
    cpus=sorted(os.sched_getaffinity(0));assert len(cpus)>=128,len(cpus)
    entries,chosen=representatives();assignments=[dict(x,rank=j,primary=j<9) for j,x in enumerate(chosen+chosen[:7])]
    folder=ROOT/'deployment_v3/public16_v1';folder.mkdir(parents=True,exist_ok=True)
    save(folder/'PROTOCOL.json',dict(status='FROZEN_FULL_TUNE_SELECTED_DEPLOYMENT_REPRESENTATIVES',entries=entries,assignments=assignments,
         nine_primary_cards_predeclared=True,seven_replica_cards_not_latency_selection=True,single_card_per_model=True,CPU_cores_per_card=8,
         no_TEST_used_to_choose_benchmark_representative=True,time=stamp()))
    children=[]
    for row,device in zip(assignments,devices):
        rank=row['rank'];log=(folder/f'card{rank:02d}.log').open('x')
        command=['taskset','-c',','.join(map(str,cpus[rank*8:(rank+1)*8])),sys.executable,'-u','-B',str(Path(__file__).with_name('vp_deployment_v3.py')),
                 'worker','--experiment',row['experiment'],'--scope','formal','--rank',str(rank)]
        child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=device))
        children.append((child,log,row))
    while any(child.poll() is None for child,_,_ in children):
        complete=sum((ROOT/'deployment_v3'/row['experiment']/'formal'/f"card{row['rank']:02d}/COMPLETE.json").exists() for _,_,row in children)
        progress(complete,16,'independent_single_card_raw_deployment');time.sleep(15)
    errors=[]
    for child,log,row in children:
        rc=child.wait();log.close()
        if rc:errors.append(dict(rank=row['rank'],experiment=row['experiment'],returncode=rc))
    assert not errors,errors
    accept()

def accept():
    import numpy as np
    folder=ROOT/'deployment_v3/public16_v1';protocol=read(folder/'PROTOCOL.json');measured=[];primary={}
    for entry in protocol['assignments']:
        p=ROOT/'deployment_v3'/entry['experiment']/'formal'/f"card{entry['rank']:02d}/COMPLETE.json";d=read(p)
        assert d['status']=='PASS_UPDATED_VLM_RAW_DEPLOYMENT_REFERENCE' and d['scenes']==128 and d['requests']==640
        assert d['original_JPEG_decode_every_request'] and d['no_cached_features_or_trajectories_as_input']
        assert len(d['validation'])==128 and all(len(x['per_noise_errors'])==5 and max(x['per_noise_errors'])==0 for x in d['validation'])
        records=read(d['timings']['path'])['records'];assert len(records)==640
        times=np.asarray([r['end_to_end_ms'] for r in records]);assert np.isfinite(times).all() and (times>0).all()
        assert abs(float(np.median(times))-d['summary']['P50_ms'])<1e-9
        assert abs(float(np.quantile(times,.95))-d['summary']['P95_ms'])<1e-9
        result=dict(**entry,**d['summary'],hardware=d['hardware'],source=ref(p));measured.append(result)
        if entry['primary']:primary[entry['family']]=result
    assert len(primary)==9
    rows=[]
    for entry in protocol['entries']:
        value=primary[entry['family']]
        rows.append(dict(experiment=entry['experiment'],P50_ms=value['P50_ms'],P95_ms=value['P95_ms'],peak_allocated_GiB=value['peak_allocated_GiB'],
             measured_experiment=value['experiment'],reuse_for='same family NAT/H50, identical deployment graph and precision; not a separate measurement of this weight' if value['experiment']!=entry['experiment'] else 'directly measured selected weight',source=value['source']))
    save(ROOT/'acceptance/VLM_DEPLOYMENT_V1.json',dict(status='PASS_VLM_SELECTED_ORIGINAL_IMAGE_DEPLOYMENT_AND_REUSE',rows=rows,all_replicas=measured,
         protocol=ref(folder/'PROTOCOL.json'),not_training_or_score_selection=True,reference_performance_not_exhaustive_best_engineering=True,
         primary_card_results_not_fastest_replica_selection=True,same_family_reuse_explicit=True,time=stamp()))
    print('VLM_DEPLOYMENT_ALL_FAMILIES_ACCEPTED',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['pool','accept']);a=p.parse_args();globals()[a.mode]()
