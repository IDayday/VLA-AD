"""Recover the same benchmark after isolating child progress reporting.

Reuse seven unchanged LoRA deployment measurements, preserve every earlier
measurement. This is a small inference-memory correction, not model training.
"""
from vp_common_v2 import *
import argparse,subprocess

def pool():
    old=read(ROOT/'deployment_v3/public16_v1/PROTOCOL.json')
    selected=[next(x for x in old['assignments'] if x['family']==family and x['primary']) for family in ['C1','C2']]
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16
    cpus=sorted(os.sched_getaffinity(0));assert len(cpus)>=128
    assignments=[dict(selected[j%2],rank=j,primary=j<2) for j in range(16)]
    folder=ROOT/'deployment_v4/public16_progressfix_v3';folder.mkdir(parents=True,exist_ok=True)
    save(folder/'PROTOCOL.json',dict(status='FULL_LANGUAGE_MASTER_RELEASE_RECHECK',assignments=assignments,old=ref(ROOT/'deployment_v3/public16_v1/PROTOCOL.json'),
        primary_cards_predeclared=[0,1],replicas_not_latency_selection=True,only_two_affected_families_remeasured=True,time=stamp()))
    children=[]
    for row,device in zip(assignments,devices):
        rank=row['rank'];log=(folder/f'card{rank:02d}.log').open('x')
        cmd=['taskset','-c',','.join(map(str,cpus[rank*8:(rank+1)*8])),sys.executable,'-u','-B',str(Path(__file__).with_name('vp_deployment_v4.py')),
             'worker','--experiment',row['experiment'],'--scope','formal_progressfix_v1','--rank',str(rank)]
        children.append((subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=dict({k:v for k,v in os.environ.items() if k!='COMPUTE_POOL_RUN_DIR'},CUDA_VISIBLE_DEVICES=device)),log,row))
    while any(c.poll() is None for c,_,_ in children):
        complete=sum((ROOT/'deployment_v4'/r['experiment']/'formal_progressfix_v1'/f"card{r['rank']:02d}/COMPLETE.json").exists() for _,_,r in children)
        progress(complete,16,'full_language_inference_master_release');time.sleep(15)
    errors=[]
    for c,log,row in children:
        rc=c.wait();log.close()
        if rc:errors.append(dict(rank=row['rank'],returncode=rc))
    assert not errors,errors
    accept()

def accept():
    import numpy as np
    old=read(ROOT/'acceptance/VLM_DEPLOYMENT_V1.json');protocol=read(ROOT/'deployment_v4/public16_progressfix_v3/PROTOCOL.json');fresh=[];primary={}
    for entry in protocol['assignments']:
        p=ROOT/'deployment_v4'/entry['experiment']/'formal_progressfix_v1'/f"card{entry['rank']:02d}/COMPLETE.json";d=read(p)
        assert d['status']=='PASS_UPDATED_VLM_RAW_DEPLOYMENT_REFERENCE' and d['scenes']==128 and d['requests']==640
        assert d['obsolete_training_master_references_removed'] and d['original_JPEG_decode_every_request'] and d['no_cached_features_or_trajectories_as_input']
        assert len(d['validation'])==128 and all(len(x['per_noise_errors'])==5 and max(x['per_noise_errors'])==0 for x in d['validation'])
        rows=read(d['timings']['path'])['records'];times=np.asarray([r['end_to_end_ms'] for r in rows]);assert len(times)==640 and np.isfinite(times).all() and (times>0).all()
        assert abs(float(np.median(times))-d['summary']['P50_ms'])<1e-9 and abs(float(np.quantile(times,.95))-d['summary']['P95_ms'])<1e-9
        result=dict(**entry,**d['summary'],hardware=d['hardware'],source=ref(p));fresh.append(result)
        if entry['primary']:primary[entry['family']]=result
    assert set(primary)=={'C1','C2'}
    rows=[]
    for row in old['rows']:
        cfg=read(ROOT/'configs'/f"{row['experiment']}.json")
        if cfg['family'] not in primary:rows.append(row);continue
        measurement=primary[cfg['family']]
        rows.append(dict(row,P50_ms=measurement['P50_ms'],P95_ms=measurement['P95_ms'],peak_allocated_GiB=measurement['peak_allocated_GiB'],
            measured_experiment=measurement['experiment'],source=measurement['source'],
            reuse_for='directly measured selected weight after obsolete FP32-master release' if row['experiment']==measurement['experiment'] else 'same-family NAT/H50 identical inference graph and precision; explicitly reused measurement'))
    save(ROOT/'acceptance/VLM_DEPLOYMENT_V2.json',dict(status='PASS_VLM_SELECTED_ORIGINAL_IMAGE_DEPLOYMENT_AND_REUSE',rows=rows,
        earlier_measurements=ref(ROOT/'acceptance/VLM_DEPLOYMENT_V1.json'),full_language_replicas=fresh,protocol=ref(ROOT/'deployment_v4/public16_progressfix_v3/PROTOCOL.json'),
        recovered_failed_task='b16_vlm_selected_raw_deployment_full_master_release_v2',parent_only_public_progress=True,prior_partial_measurements_preserved=True,reason='Full-language leaves were materialized correctly but an audit reference list retained obsolete FP32 training masters; refreshing that list releases training-only memory without changing arithmetic.',
        seven_unchanged_LoRA_families_reused=True,not_fastest_replica_selection=True,no_score_or_weight_change=True,time=stamp()))
    print('VLM_SELECTED_RAW_DEPLOYMENT_V2_ACCEPTED',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['pool','accept']);a=p.parse_args();globals()[a.mode]()
