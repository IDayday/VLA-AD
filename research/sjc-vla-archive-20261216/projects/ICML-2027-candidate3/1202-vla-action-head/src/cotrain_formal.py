"""Freeze all co-training arms and replay the dense policy at its actual deployment budget."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

from residual_panel import ROOT,read,sha
from pack_labels import atomic_json
from simscale_cotrain import RECIPES,SEEDS,GEOMETRY

PANEL=ROOT/'evidence/native/tune-panels/confirmation.json'
NOTE=ROOT/'notes/cotrain-formal-contract.md'


def directory(scale):
    return ROOT/f'configs/cotrain-formal-{scale}-v1'


def training(scale):
    return ROOT/f'runs/simscale-cotrain-{scale}-v1'


def freeze(scale):
    import torch
    fit=training(scale);out=directory(scale);out.mkdir(parents=True,exist_ok=True)
    if not read(fit/'PASS.json')['status']=='PASS':raise ValueError('All co-training fits must be accepted')
    policies=[];expect=20000 if scale=='20k' else 85813
    for recipe in RECIPES:
        members=[]
        for seed in SEEDS:
            name=f'{recipe}-s{seed}';p=fit/name/'fixed.pt'
            state=torch.load(p,map_location='cpu',weights_only=True)
            ident=state['identity']
            if ident['epochs']!=24 or ident['real']!=expect or ident['recipe']!=recipe or ident['smoke'] or state['seed']!=seed:
                raise ValueError('Co-training exposure or epoch changed')
            if state['config']['readout']!='dense' or state['config']['geometry']!='executed':
                raise ValueError('Unexpected decoder')
            members.append({'weights':str(p),'sha256':sha(p)})
        for i in range(len(members)+1):
            selected=members if i==len(members) else [members[i]]
            suffix='ensemble' if i==len(members) else 's'+str(SEEDS[i])
            policies.append({'name':f'cotrain-{recipe}-{suffix}','kind':'clean','sensor':'front','budget':64,
                             'dense_choices':1024,'prior':state['config']['prior'],'geometry_file':str(GEOMETRY),'members':selected})
    doc={'policies':policies,'geometry_sha256':sha(GEOMETRY),'training_count':expect,'source_sha256':sha(fit/'PASS.json'),
         'protocol_sha256':sha(NOTE),'selection':'all four fixed seeds and a fixed equally weighted ensemble from all four recipes',
         'primary':'cotrain-synthetic_both-ensemble','paired_own_baseline':'cotrain-extra_real-ensemble',
         'earlier_spatial_formal_opened':True,'interval':.5}
    path=out/'policies.json'
    if path.exists() and read(path)!=doc:raise ValueError('Conflicting fixed policy specification')
    if not path.exists():atomic_json(path,doc)
    atomic_json(out/'PASS.json',{'status':'PASS','specs_sha256':sha(path),'models':20,'geometry_sha256':sha(GEOMETRY)})


def replay(a):
    import torch
    from deploy_policy import FrozenPolicy
    from panel_inference import Observations
    cfg=read(directory(a.scale)/'policies.json');source=Observations('front','TUNE')
    fit=training(a.scale)
    requested=[s for s in cfg['policies'] if s['name'].endswith('-s1202') or s['name'].endswith('-ensemble')]
    if len(requested)!=8:raise ValueError('Expected one single and one fusion from each recipe')
    checks=[]
    for s in requested:
        case=s['name'].removeprefix('cotrain-').rsplit('-',1)[0]
        base=fit/(case+'-s1202')/'all.npz'
        with np.load(base) as z:
            tokens=z['token'][:48];old=z['action_id'][:48]
        m=FrozenPolicy(s,'cuda:0')
        ids=source.predict(m,tokens,48)
        if s['name'].endswith('-s1202') and not np.array_equal(ids,old):
            raise ValueError(f'Original full-menu co-training choices differ for {case}')
        if len(ids)!=48 or (ids<0).any() or (ids>=1024).any():raise ValueError('Invalid full action selection')
        checks.append({'name':s['name'],'rows':48,'ids':ids.tolist()})
        del m
    stamp={'status':'PASS','scale':a.scale,'signature':sha(directory(a.scale)/'policies.json'),'replays':checks}
    dest=a.out or directory(a.scale)/'DSW-PASS.json'
    dest.parent.mkdir(parents=True,exist_ok=True);atomic_json(dest,stamp)


def predict(a):
    src=directory(a.scale)/'policies.json';parent=ROOT/f'runs/cotrain-formal-{a.scale}-v1'
    args=[sys.executable,'-B','-u',str(ROOT/'src/predict_frozen.py'),'--specs',str(src),'--split',a.split,
          '--out',str(parent/a.split),'--batch','48','--devices','16']
    if a.split=='TUNE':args.extend(['--panel',str(PANEL)])
    subprocess.run(args,check=True)
    receipt=read(parent/a.split/'PASS.json');expected={'TUNE':15859,'TEST':12146,'NAVHARD':5912}[a.split]
    if receipt['rows']!=expected or receipt['policies']!=20:raise ValueError('Incomplete formal co-training policies')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('freeze','replay','predict'));p.add_argument('--scale',choices=('20k','full'),required=True)
    p.add_argument('--split',choices=('TUNE','TEST','NAVHARD'));p.add_argument('--out',type=Path);a=p.parse_args()
    if a.phase=='freeze':freeze(a.scale)
    elif a.phase=='replay':replay(a)
    else:predict(a)
