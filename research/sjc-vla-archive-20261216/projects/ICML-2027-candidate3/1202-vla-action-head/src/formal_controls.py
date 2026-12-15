"""Freeze and deploy the already selected, independent-confirmation control models."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

from pack_labels import atomic_json

ROOT=Path(__file__).resolve().parents[1]
CONTRACT=ROOT/'configs/formal-controls-v1'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def freeze():
    src=ROOT/'configs/selection/sensor-confirmation-v1.json'
    evidence=ROOT/'results/sensor-confirmation-v1.json'
    rows=read(evidence)['controls']
    def rank(name):
        scores=np.asarray(rows[name]['ensemble'])
        return (min(scores-[93.,90.7]),scores.sum(),name)
    selected=max(rows,key=rank)
    if selected!='front/executed-topk':
        raise ValueError('The direct front-view deployment protocol does not match the selected model')
    eligible=[s for s in read(src)['policies'] if s['sensor']=='front']
    if len(eligible)!=8:raise ValueError('Expected three seeds and one ensemble for each geometry')
    chosen=next(s for s in eligible if s['name']=='front--executed-topk-ensemble--direct-k64')
    CONTRACT.mkdir(parents=True,exist_ok=True)
    external={k:v for k,v in chosen.items() if k not in ('dev_prediction','dev_sha256')}
    path=CONTRACT/'policies.json'
    frozen=CONTRACT/'primary.json'
    if path.exists() or frozen.exists():
        raise ValueError('Formal control policy files already exist')
    source_files=[src,evidence,ROOT/'src/predict_frozen.py',ROOT/'src/deploy_policy.py',
        ROOT/'src/native/score.py',ROOT/'src/native/score_many.py',ROOT/'src/eval_run.py',Path(__file__).resolve(),
        ROOT/'src/action_head.py',ROOT/'src/tracking_geometry.py',
        *[ROOT/'cache/vlm-manifests'/(k+'.json') for k in ('TEST','NAVHARD')],
        *[ROOT/'cache/corpus-v1'/k/'complete.json' for k in ('TEST','NAVHARD')]]
    for s in eligible:
        for m in s['members']:
            if sha(Path(m['weights']))!=m['sha256']:raise ValueError('Model weights changed')
    for s in eligible:
        for k in ('dev_prediction','dev_sha256'):s.pop(k)
    atomic_json(frozen,external)
    atomic_json(path,{'policies':eligible,'primary':chosen['name'],'split':'TEST and NAVHARD, all official cases',
                      'test_before_freeze':False,'selection':'maximize smaller distance to 93/90.7 on independent confirmation, then sum',
                      'scope':'previously fixed conventional controls; target outcomes stay sealed while the scientific method is developed',
                      'source_sha256':{str(p):sha(p) for p in source_files},'utc':datetime.now(timezone.utc).isoformat()})
    print(selected,sha(path),sha(frozen))


def predict():
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(devices)!=16 or len(set(devices))!=16:raise ValueError('Need 16 bound devices')
    specs=CONTRACT/'policies.json'
    policies=read(specs)['policies']
    if len(policies)!=8:raise ValueError('Each split has eight preregistered exact policies')
    parent=ROOT/'runs/formal-controls-v1'
    parent.mkdir(parents=True,exist_ok=True)
    children=[]
    for i,split in enumerate(('TEST','NAVHARD')):
        output=parent/split
        output.mkdir(exist_ok=True)
        log=(output/'launcher.log').open('a')
        argv=[sys.executable,'-B','-u',str(ROOT/'src/predict_frozen.py'),'--specs',str(specs),'--split',split,
              '--out',str(output),'--batch','32','--devices','8']
        env={**os.environ,'CUDA_VISIBLE_DEVICES':','.join(devices[8*i:8*i+8])}
        children.append((split,subprocess.Popen(argv,env=env,stdout=log,stderr=subprocess.STDOUT),log))
    for split,process,log in children:
        status=process.wait()
        log.close()
        if status:raise RuntimeError(f'Failed formal predictions on {split}')
        expected=set(r['token'] for r in read(ROOT/'cache/vlm-manifests'/(split+'.json'))['rows'])
        for spec in policies:
            with np.load(parent/split/(spec['name']+'.npz')) as z:
                vals=z['token']
                if len(vals)!=len(expected) or set(vals)!=expected:
                    raise ValueError(f'Incomplete formal predictions {split} {spec["name"]}')
    atomic_json(parent/'PASS.json',{'status':'PASS','official_trajectories':{'TEST':12146,'NAVHARD':5912},
                'policies':len(policies),'contracts_sha256':sha(specs)})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('freeze','predict'))
    a=p.parse_args()
    freeze() if a.action=='freeze' else predict()
