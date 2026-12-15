"""Select auxiliary camera reads on held-source training predictions, then export the development commands."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch
from pack_labels import atomic_json
from policy_credit_panel import BASE
from policy_credit_assess import actions,ground,measure,pair,LEVELS
from policy_credit_train import Observed
from residual_panel import ROOT,read,sha
from side_readout import MODES,SEEDS,SideHead,CameraBank
from side_training import GRID,estimate
from tracking_geometry import load_vocabulary

FIT=ROOT/'runs/side-camera-train-v1';SEL=ROOT/'evidence/side-camera-v1/selection.json';DEV=ROOT/'runs/side-camera-dev-v1'


def selection():
    grid=read(FIT/'PASS.json')
    if grid['ranks']!=16:raise ValueError('Missing camera fits')
    controls={};points={};selections={}
    for role in ('val','hold'):
        if role=='hold' and not SEL.exists():raise ValueError('Freeze the validation choice before access')
        truth=ground(role)
        with np.load(BASE/'TRAIN/menu.npz') as z:base=z['base'][truth['index']]
        groups={}
        for m in MODES:
            each=[]
            for s in SEEDS:
                dest=FIT/f'{m}-s{s}';p=dest/'evaluation.npz'
                if sha(p)!=read(dest/'PASS.json')['pred_sha']:raise ValueError('Forecast changed')
                with np.load(p) as z:
                    idx={i:j for j,i in enumerate(z['index'])};use=[idx[i] for i in truth['index']]
                    np.testing.assert_array_equal(z['token'][use],truth['token']);each.append(z['delta'][use])
            arr=np.stack(each)
            for ensemble in (False,True):
                k=m+('-ensemble' if ensemble else '')
                if role=='val':
                    curve=[]
                    for alpha in LEVELS:
                        scores={k:float(np.nanmean(v)) for k,v in measure(truth,actions(base,arr,alpha,ensemble)).items()}
                        curve.append({'alpha':alpha,'value':.5*(scores['v1']+scores['v2']),'scores':scores})
                    points[k]=curve;selections[k]=max(curve,key=lambda x:(x['value'],-x['alpha']))
                else:groups[k]=measure(truth,actions(base,arr,selections[k]['alpha'],ensemble))
        if role=='val':
            SEL.parent.mkdir(parents=True,exist_ok=True)
            record={'status':'PASS','choices':selections,'curves':points,'recordings':len(set(truth['session'])),'fits':sha(FIT/'PASS.json')}
            if SEL.exists() and read(SEL)!=record:raise ValueError('Validation selection changed')
            if not SEL.exists():atomic_json(SEL,record)
        else:
            for suffix in ('','-ensemble'):
                for mode in ('sides','swapped','panorama'):
                    controls[mode+suffix]=pair(groups[mode+suffix],groups['front'+suffix],truth['session'])
            atomic_json(SEL.with_name('hold.json'),{'status':'PASS','selection':sha(SEL),'rows':len(base),'compared_to_same_front':controls})


def worker(r):
    mode,seed=GRID[r];device=torch.device('cuda:0');torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    obs=Observed(BASE/'TUNE-dev',device);cam=CameraBank('TUNE',obs.tokens,device,mode)
    folder=FIT/f'{mode}-s{seed}';p=folder/'head.pt'
    if sha(p)!=read(folder/'PASS.json')['weights_sha']:raise ValueError('Changed camera weights')
    net=SideHead().to(device)
    net.load_state_dict(torch.load(p,map_location='cpu',weights_only=False)['model'])
    delta=estimate(net,obs,cam,np.arange(len(obs.tokens)),device)
    np.savez_compressed(DEV/f'rank-{r:02d}.npz',token=obs.tokens,delta=delta)


def predict():
    DEV.mkdir(parents=True,exist_ok=True)
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(devices)!=16 or len(set(devices))!=16:raise ValueError('Expected one full paired seed grid')
    jobs=[]
    for r,d in enumerate(devices):
        log=(DEV/f'worker-{r:02d}.log').open('a');jobs.append((subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).resolve()),
           'predict','--rank',str(r)],env={**os.environ,'CUDA_VISIBLE_DEVICES':d},stdout=log,stderr=subprocess.STDOUT),log))
    res=[]
    for j,lg in jobs:res.append(j.wait());lg.close()
    if any(res):raise RuntimeError(f'Development predictions failed {res}')
    with np.load(BASE/'TUNE-dev/menu.npz') as z:ids=z['ids'];base=z['base'];tok=z['token']
    sel=read(SEL)['choices'];words=load_vocabulary();policies=[]
    def save(name,chosen):
        f=DEV/(name+'.npz');np.savez_compressed(f,token=tok,action_id=chosen,poses=words[chosen])
        policies.append({'name':name,'path':str(f),'interval':.1,'sha256':sha(f)})
    save('side-base',ids[np.arange(len(tok)),base.argmax(1)])
    for mode in MODES:
        ds=[]
        for seed in SEEDS:
            r=GRID.index((mode,seed))
            with np.load(DEV/f'rank-{r:02d}.npz') as z:
                np.testing.assert_array_equal(z['token'],tok);ds.append(z['delta'])
        d=np.stack(ds)
        for i,act in enumerate(actions(base,d,sel[mode]['alpha'],False)):save(f'side-{mode}-s{SEEDS[i]}',ids[np.arange(len(tok)),act])
        act=actions(base,d,sel[mode+'-ensemble']['alpha'],True)[0];save('side-'+mode+'-ensemble',ids[np.arange(len(tok)),act])
    atomic_json(DEV/'policies.json',{'policies':policies})
    atomic_json(DEV/'PASS.json',{'status':'PASS','rows':len(tok),'policies':len(policies),'selection':sha(SEL)})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('select','predict'));p.add_argument('--rank',type=int);a=p.parse_args()
    if a.phase=='select':selection()
    elif a.rank is not None:worker(a.rank)
    else:predict()
