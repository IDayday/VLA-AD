"""DSW-only updated-language generation/official raw-v2 score smoke.

The tiny panel is an engineering check, never a population ePDMS estimate.
"""
from vp_common_v2 import *
import argparse,fcntl,subprocess,pickle,lzma

def arguments():
    return ['--experiment','S226','--segment','0','--population','TRAIN',
            '--scope','dsw_eval_v1','--training-scope','real16_v1','--case-limit','2']

def verify():
    setup('eval_smoke_verify')
    import torch,numpy as np
    from vp_model_v3 import Model,Reader
    from vp_evaluate_v2 import location
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    source=ROOT/'runs/S226/real16_v1/segment00/COMPLETE.json';proof=read(source)
    saved=torch.load(proof['weights']['path'],map_location='cpu',weights_only=False,mmap=True)
    model=Model(saved['config']);model.restore_actor(saved['actor']);model.eval().requires_grad_(False)
    reader=Reader();meta=read(NV/'resources/DATA.json');records=[]
    folder=ROOT/'engineering/evaluation/dsw_eval_v1/S226/segment00/TRAIN'
    for i in meta['indices']['TRAIN'][:2]:
        row=dict(meta['rows'][i],domain='REAL',identity='REAL|'+meta['rows'][i]['token'])
        packet=read(folder/'generation/cases'/row['token']/'COMPLETE.json');actual=np.load(packet['array']['path'])
        # Force raw images, independently of the exact frozen-input acceleration.
        item=reader.one(row);assert item['features'] is not None
        if isinstance(item['features'],dict):assert 'language_inputs' not in item['features']
        with torch.no_grad():
            h,_=model.hidden(item['features'])
            replay=np.array([model.trajectory(h,item['aux'][None].cuda(),row['token'],n).float().cpu().numpy() for n in range(5)])
        error=float(np.max(np.abs(actual-replay)));assert error==0.,error
        assert packet['model_source']==ref(source) and actual.shape==(5,8,3)
        records.append(dict(index=i,token=row['token'],five_noise_shape=list(actual.shape),max_restore_and_raw_difference=error,
                            nonzero_difference_from_original_IL=float(np.max(np.abs(actual-np.array(reader.plans[i,0]))))))
    save(ROOT/'engineering/evaluation/dsw_eval_v1/RAW_REPLAY.json',dict(status='PASS_UPDATED_VLM_FIVE_NOISE_RESTORED_RAW_REPLAY',
        model=ref(source),cases=records,engineering_only=True,no_population_PDMS_claim=True))

def raw_metric():
    setup('eval_smoke_raw_metric','v2')
    import numpy as np
    from nv2_common import scoring,sampling
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    sim,scorer,traffic=scoring();samp=sampling();meta=read(NV/'resources/DATA.json');records=[]
    folder=ROOT/'engineering/evaluation/dsw_eval_v1/S226/segment00/TRAIN'
    for i in meta['indices']['TRAIN'][:2]:
        row=meta['rows'][i];packet=read(folder/'generation/cases'/row['token']/'COMPLETE.json');plans=np.load(packet['array']['path'])
        cachefile=read(NV/f'results/TRAIN/case{i:06d}/COMPLETE.json')['cache']
        with lzma.open(cachefile,'rb') as f:cache=pickle.load(f)
        for n,plan in enumerate(plans):
            value,states=pdm_score(cache,Trajectory(plan),samp,sim,scorer,traffic)
            d=value.iloc[0].to_dict();assert np.isfinite(states).all() and np.isfinite(d['pdm_score'])
            records.append(dict(index=i,token=row['token'],noise=n,pdm_score=float(d['pdm_score']),state_shape=list(states.shape)))
    save(ROOT/'engineering/evaluation/dsw_eval_v1/RAW_METRIC.json',dict(status='PASS_UPDATED_VLM_REAL_TRAJECTORY_OFFICIAL_V2_RAW_SCORING',
        records=records,engineering_only=True,actual_policy_joint_EC_not_estimated_on_tiny_panel=True))

def run():
    with (B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+') as lock:
        print('WAITING_DSW_EVAL_LOCK',flush=True);fcntl.flock(lock,fcntl.LOCK_EX)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',PYTHONDONTWRITEBYTECODE='1')
        commands=[['vp_evaluate_v2.py','generate',*arguments()],['vp_eval_smoke_v1.py','verify'],['vp_eval_smoke_v1.py','raw_metric']]
        for command in commands:
            print('EVAL_SMOKE_PHASE',command[0:2],flush=True)
            subprocess.run([sys.executable,'-u','-B',str(ROOT/'code'/command[0]),*command[1:]],check=True,env=env)
        save(ROOT/'acceptance/UPDATED_VLM_EVALUATION_DSW_V1.json',dict(status='PASS_UPDATED_VLM_EVALUATION_DSW',
            replay=ref(ROOT/'engineering/evaluation/dsw_eval_v1/RAW_REPLAY.json'),raw_scoring=ref(ROOT/'engineering/evaluation/dsw_eval_v1/RAW_METRIC.json'),
            engineering_source='S226 actual16 two-update weights, not formal training performance',five_noises=True,
            full_population_actual_joint_EC_still_required=True,time=stamp()))
        print('UPDATED_VLM_EVAL_DSW_PASS',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['run','verify','raw_metric']);a=p.parse_args();globals()[a.mode]()
