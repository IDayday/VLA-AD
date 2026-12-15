"""Evaluate hard and one-sixth matched BC readouts in the fixed native HUGSIM panel."""

import argparse
from collections import defaultdict
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np

import anchor_hug
from anchor_explore import PACKAGE
from bc_less_pull import CONTROL, MODELS, NAME_HARD, NAME_SMALL, PLAN, ROOT, RULE, TASK, digest, read, unchanged
from hug_panel import CONTROLLER, HOME
from hug_readout import module
from hug_panel_replication import paired
from hug_search import NODE, RUNTIME, episode


GROUP='c4-vla1202-bc-less-pull-hug'
SELECT=ROOT/'panel.json'
CONTROL='anchor-'+CONTROL
PURE='anchor-bc-mean-pure-control'
PLUGIN={'anchor-bc-mean-hard-control':Path(__file__).with_name('anchor_control_actor.py'),
        NAME_SMALL:Path(__file__).with_name('anchor_actor.py')}


def model(name):
    if name==NAME_HARD:
        path=HOME/name/'policy.json'
        aid=read(HOME/name/'hug-entry.json')
        if aid['weights_sha256']!=digest(path) or read(path)['rule']!={**RULE,'alpha':0.}:
            raise ValueError('The existing physical hard BC control changed')
        return name,path
    parent=HOME/CONTROL/'policy.json'
    old=read(parent)
    name='anchor-'+name
    path=HOME/name/'policy.json'
    unchanged(path,{**old,'rule':{**RULE,'alpha':1/6}})
    chosen=PLUGIN[NAME_SMALL]
    unchanged(path.parent/'hug-entry.json',{'kind':'custom','method':name,'weights':str(path),'weights_sha256':digest(path),
                                            'plugin':str(chosen),'plugin_sha256':digest(chosen)})
    return name,path


def verified():
    import torch

    torch.set_num_threads(1)
    fixture=PACKAGE/'example-features.npz'
    with np.load(fixture,allow_pickle=False) as x:
        tokens=x['tokens'].tolist()
        arr=[torch.from_numpy(x[k]) for k in ('z','query','aux')]
    for name in MODELS:
        arm,config=model(name)
        path=ROOT/'NAVTEST'/(name+'.json')
        forecasts=read(path)
        ledger={v:read(ROOT/'NAVTEST'/f'{v}-ledger.json')['strategies'][name] for v in ('v1','v2')}
        if any(s['forecast_sha256']!=digest(path) or s['native_receipt_sha256']!=digest(TASK/s['native_receipt']) for s in ledger.values()):
            raise ValueError('The real fixed NAVTEST actor identity differs')
        pred=module('physical_bc_'+name.replace('-','_'),PLUGIN[name]).load_policy(config)(*arr).numpy()
        target=np.asarray([forecasts[t] for t in tokens],dtype=np.float32)
        maxdiff=float(np.abs(pred-target).max())
        if pred.shape!=(len(tokens),8,3) or maxdiff>1.e-5:
            raise ValueError('Live HUGSIM control does not reproduce the target-scored physical readout')
        proof={'checkpoint':digest(config),'actor':digest(PLUGIN[name]),'n':len(tokens),'max_error':maxdiff,'NAVTEST':ledger}
        # The established single hard arm already has an immutable engineering proof.
        sealed=anchor_hug.ROOT/'hug-proofs'/(name+'.json')
        if sealed.exists():
            p=read(sealed)
            if any(p[k]!=proof[k] for k in ('checkpoint','actor')):
                raise ValueError('Earlier HUGSIM engineering used a different control')
        else:
            unchanged(sealed,proof)
        unchanged(ROOT/'HUG-identities'/(name+'.json'),proof)
        print(arm,maxdiff,{v:row['eligible'] for v,row in ledger.items()},flush=True)


def launch(name, stage):
    with (patch.object(anchor_hug,'model',model),patch.object(anchor_hug,'ACTOR',PLUGIN[name]),
          patch.object(anchor_hug,'SELECTION',SELECT)):
        anchor_hug.launch(name,stage)


def submit(name,stage):
    job=f'c4-e4-bc-less-pull-hug-{stage}-{name}'
    receipt=TASK/'records/edge-cluster/tasks'/(job+'.json')
    if receipt.is_file():
        return
    arm,_=model(name)
    src=[PLAN,ROOT/'HUG-identities'/(name+'.json'),RUNTIME/arm/'smoke/complete.json']
    if stage=='full':
        src.append(SELECT)
    cmd=[sys.executable,'-B','src/edge_cluster/submit.py',job,'--group',GROUP,'--job',NODE,
         '--gpus','16','--cpus','80','--mem-gb','345','--priority','-10','--after','c4-e4-bc-expansion-train']
    for f in (Path(__file__),PLUGIN[name],Path(__file__).with_name('anchor_hug.py'),TASK/'src/edge_hugsim/actor.py'):
        cmd.extend(['--code',str(f.relative_to(TASK))])
    for f in src:
        cmd.extend(['--require-input',str(f.relative_to(TASK))])
    cmd.extend(['--','{python}','-Bu','src/edge_target_explore/bc_less_pull_hug.py',stage,'--name',name])
    subprocess.run(cmd,check=True,cwd=TASK,stdout=subprocess.DEVNULL)
    print(job,flush=True)


def compare():
    panel=anchor_hug.roster()
    tokens=[r['scenario_id'] for r in panel]
    native={model(name)[0]:name for name in MODELS}
    values={}
    receipt={}
    for key in (*native,CONTROL,PURE):
        path=RUNTIME/key/'gate'
        p=path/'complete.json'
        m=read(p)
        if (m['scenes'],m['controller'])!=(32,CONTROLLER):
            raise ValueError('The fielded native causal panel changed')
        values[key]=dict(episode(path/'episodes'/key/t/'accepted.json') for t in tokens)
        receipt[key]=digest(p)
    means={k:float(np.mean([v['metrics']['hdscore'] for v in rows.values()])) for k,rows in values.items()}
    strata=defaultdict(list)
    for item in panel:
        strata[item['dataset']].append(item['scenario_id'])
    counters={}
    eligible={}
    for actor,name in native.items():
        actual=read(ROOT/'HUG-identities'/(name+'.json'))['NAVTEST']
        difference=paired(values,actor,CONTROL,tokens)
        source={k:paired(values,actor,CONTROL,rows) for k,rows in strata.items()}
        counters[name]={'NAVTEST':actual,'relative_to_one_third':difference,'relative_to_pure':paired(values,actor,PURE,tokens),
                        'source_comparisons':source}
        if (any(row['eligible'] for row in actual.values()) and difference['difference']>=.019
                and sum(r['difference']>=0 for r in source.values())>=2):
            eligible[name]=means[actor]
    best=max(eligible,key=eligible.get) if eligible else None
    unchanged(SELECT,{'full_nomination':best,'means':means,'controls':counters,'panel_receipts':receipt,
                      'study_sha256':digest(PLAN),'scope':'fixed 32-case actual target selection'})
    if best:
        submit(best,'full')
    print(means,best,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('verify','smoke','gate','full','submit','compare'))
    p.add_argument('--name',choices=MODELS)
    a=p.parse_args()
    if a.action in ('smoke','gate','full'):
        launch(a.name,a.action)
    elif a.action=='submit':
        for name in MODELS:
            submit(name,'gate')
    else:
        {'verify':verified,'compare':compare}[a.action]()
