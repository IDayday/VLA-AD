"""Test a frozen action head on a changed controller, with fixed scenes and commands."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from clean_head import CleanConfig, CleanHead
from pack_labels import atomic_json

ROOT = Path(__file__).resolve().parents[1]
PLANTS = ('default', 'slow-steering', 'slow-longitudinal')
FREEZE = ROOT/'configs/shift/dev-freeze.json'


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def model_files():
    names = []
    for kind in ('executed-fill', 'executed-dense', 'nominal-fill', 'nominal-budget'):
        for seed in (1202,1203,1204):
            names.append(f'{kind}-20k-s{seed}')
    for kind in ('executed-budget','fixed-fill'):
        names.extend([f'{kind}-20k-s{s}' for s in (1202,1203)])
    return [(name, ROOT/'runs/clean-trials-v1'/name/'best.pt') for name in names]


def geometry_path(name):
    if name=='default':return ROOT/'cache/clean-execution/geometry.npz'
    return ROOT/'cache/control_shift'/name/'geometry.npz'


def freeze():
    if FREEZE.exists():raise FileExistsError('The development comparison is already frozen')
    receipt={'panel':str(ROOT/'cache/clean_bank/TUNE-dev.json'),
             'panel_sha256':fingerprint(ROOT/'cache/clean_bank/TUNE-dev.json'),
             'models':[{'name':n,'weights':str(p),'sha256':fingerprint(p)} for n,p in model_files()],
             'controllers':{p:fingerprint(geometry_path(p)) for p in PLANTS},
             'estimand':'target native v2 no-EC in same offline menu of 64; correct minus stale tables, per-model, paired by session',
             'flip_margin_primary':.02,'flip_margin_sensitivity':[0.,.05],
             'comparisons':['all native commands','pairs with opposite source and target margins exceeding threshold',
                            'stable source and target margins exceeding threshold','exact response delta versus zero'],
             'primary_family':'executed-fill-20k natural TRAIN seed 1202/1203/1204, native default-dev chosen epochs',
             'controller_information':'fixed known physics model and numeric parameters only. No updates on target rollouts or target scores.'}
    atomic_json(FREEZE,receipt)


def worker(rank,output):
    lock=json.loads(FREEZE.read_text());record=lock['models'][rank]
    path=Path(record['weights'])
    if fingerprint(path)!=record['sha256']:raise ValueError('Model changed')
    d=ROOT/'cache/clean_bank/v2.2-TUNE-dev';tokens=np.load(d/'token.npy');ids_np=np.load(d/'candidate_ids.npy').astype(np.int64)
    corpus=ROOT/'cache/corpus-v1/TUNE';all_tokens=np.load(corpus/'tokens.npy');index={t:i for i,t in enumerate(all_tokens)}
    rows=[index[t] for t in tokens];device=torch.device('cuda:0')
    prefix=torch.from_numpy(np.load(corpus/'prefix.npy',mmap_mode='r')[rows]).to(device)
    aux=torch.from_numpy(np.load(corpus/'aux.npy',mmap_mode='r')[rows]).to(device)
    ids=torch.from_numpy(ids_np).to(device)
    state=torch.load(path,map_location='cpu',weights_only=False);cfg=CleanConfig(**state['config'])
    for plant in PLANTS:
        table=geometry_path(plant)
        if fingerprint(table)!=lock['controllers'][plant]:raise ValueError('Controller table changed')
        model=CleanHead(cfg,table,device);model.load_state_dict(state['model']);model.eval()
        values=[];chosen=[]
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            for start in range(0,len(aux),64):
                sl=slice(start,start+64);score,prior,_,_,_,_=model.decode(prefix[sl],aux[sl],ids[sl],cfg.budget)
                policy_score=score.mean(-1)+cfg.prior*torch.log_softmax(prior.float(),dim=-1).gather(1,ids[sl])
                chosen.append(policy_score.argmax(1).cpu().numpy());values.append(score[:,:,-1].float().cpu().numpy())
        # Restricted shortlist assigns unqueried actions a sentinel. Its preference diagnostic must
        # report joint coverage and use only pairs both actually estimated under both controllers.
        np.savez(output/f'{record["name"]}-{plant}.npz',token=tokens,candidate_ids=ids_np,
                 selected_slot=np.concatenate(chosen),v2_estimate=np.concatenate(values),epoch=state['epoch'])
        del model;torch.cuda.empty_cache()


def main():
    p=argparse.ArgumentParser();p.add_argument('--freeze',action='store_true');p.add_argument('--rank',type=int);p.add_argument('--out',type=Path,default=ROOT/'runs/controller-test-dev');a=p.parse_args()
    if a.freeze:freeze();return
    a.out.mkdir(parents=True,exist_ok=True)
    if a.rank is not None:worker(a.rank,a.out);return
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(set(devices))!=len(model_files()):raise RuntimeError('All frozen models require a device')
    jobs=[]
    for i,device in enumerate(devices):
        cmd=[sys.executable,'-B','-u',str(Path(__file__).resolve()),'--out',str(a.out),'--rank',str(i)]
        log=(a.out/f'rank-{i}.log').open('a');proc=subprocess.Popen(cmd,env={**os.environ,'CUDA_VISIBLE_DEVICES':device},stdout=log,stderr=subprocess.STDOUT);jobs.append((proc,log))
    status=[]
    for proc,log in jobs:status.append(proc.wait());log.close()
    if any(status):raise RuntimeError(f'Controller-shift prediction failed: {status}')
    atomic_json(a.out/'PASS.json',{'status':'PASS','freeze':fingerprint(FREEZE),'policies':len(jobs),'plants':list(PLANTS)})

if __name__=='__main__':main()
