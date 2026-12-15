"""Match the qualified B to three fixed complete NavHard control policies."""

from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from anchor_explore import OLD, PACKAGE, TASK, digest, read, unchanged
from bc_expand import bind
from ensemble_navhard_exact import HOME as B_ROOT, NAME as B, base_observations, WORKERS
from hug_panel import HOME as POLICIES
from hug_readout import module
from six_hard_closure import HARD, LOCK as HARD_FREEZE


ROOT = OLD / 'navhard-b-control-decomposition'
PURE = 'anchor-bc-mean-pure-control'
SINGLE = 'anchor-bc-mean-joint-a33'
CONTROLS = (PURE,SINGLE,HARD)
LOCK = ROOT/'frozen.json'


def registration():
    earlier=read(B_ROOT/'accepted.json')
    source=B_ROOT/'native/complete.json'
    if earlier['strategy']!=B or (earlier['requests'],earlier['groups'],earlier['recordings'])!=(5912,225,34) or earlier['native_sha256']!=digest(source):
        raise ValueError('B must keep its previously full accepted NavHard forecasts')
    models={}
    for arm in CONTROLS:
        entry=POLICIES/arm/'hug-entry.json'
        actor=read(entry)
        if actor['method']!=arm or any(digest(Path(actor[k]))!=actor[k+'_sha256'] for k in ('plugin','weights')):
            raise ValueError('Changed original active control')
        models[arm]=bind(entry)
    if models[HARD]!=read(HARD_FREEZE)['hard_entry']:
        raise ValueError('Need the same exact hard mean control as HUGSIM NAVTEST and WOD')
    b=read(POLICIES/B/'hug-entry.json')
    config=read(Path(b['weights']))
    reference=read(Path(read(POLICIES/SINGLE/'hug-entry.json')['weights']))['reference_weights']
    if reference!=read(Path(read(POLICIES/PURE/'hug-entry.json')['weights']))['reference_weights']:
        raise ValueError('The original single-proposal and pure BC arms do not share physical reference weights')
    root=read(TASK/config['freeze'])
    if read(TASK/root['reference']['checkpoint'])['reference_weights']!=reference:
        raise ValueError('B does not use the same exact three weight files')
    unchanged(LOCK,{'B_navhard':bind(B_ROOT/'accepted.json'),'B_native':bind(source),'same_three_BC':reference,
             'controls':models,'hard_registered':bind(HARD_FREEZE),'benchmark':'full native 225/5912 NavHard',
             'all_actor_batch_size':1,'role_in_selection':'fixed baselines, no new A/B candidate'})
    return read(LOCK)


def control_actors():
    torch.set_num_threads(1)
    models=read(LOCK)['controls']
    actors={}
    for n,file in models.items():
        path=TASK/file['path']
        if bind(path)!=file:raise ValueError('Changed original control')
        entry=read(path)
        actor,checkpoint=[Path(entry[k]) for k in ('plugin','weights')]
        if (digest(actor),digest(checkpoint))!=(entry['plugin_sha256'],entry['weights_sha256']):
            raise ValueError('Changed original deployment plugin or weights')
        actors[n]=module('replay_navhard_B_control_'+n,actor).load_policy(checkpoint)
    return actors


@torch.inference_mode()
def forward(rows):
    m,data=base_observations()
    actors=control_actors()
    result={n:np.empty((len(rows),8,3),dtype=np.float32) for n in CONTROLS}
    for i in range(0,len(rows),32):
        batch=rows[i:i+32]
        f=m.gather(batch)
        z,q,aux=f['z'],f['query'],torch.from_numpy(data[batch])
        for n,model in actors.items():
            for t in range(len(batch)):
                result[n][i+t]=model(z[t:t+1],q[t:t+1],aux[t:t+1]).numpy()[0]
    return rows,result


def export():
    registration()
    m,_=base_observations()
    ids=m.tokens.astype(str)
    blocks=m.coordinates[:,0]
    partitions=[np.flatnonzero(np.isin(blocks,c)) for c in np.array_split(np.unique(blocks),WORKERS)]
    paths={a:np.full((len(ids),8,3),np.nan,np.float32) for a in CONTROLS}
    with ProcessPoolExecutor(max_workers=WORKERS,mp_context=multiprocessing.get_context('spawn')) as pool:
        for rows,pred in pool.map(forward,partitions):
            for n,d in pred.items():paths[n][rows]=d
    forecasts={}
    for name,plan in paths.items():
        if len(set(ids))!=5912 or not np.isfinite(plan).all():raise ValueError('Incomplete physical native candidate')
        path=ROOT/(name+'.json')
        unchanged(path,dict(zip(ids.tolist(),plan.tolist(),strict=True)))
        forecasts[name]=bind(path)
    unchanged(ROOT/'exports.json',{'controls':forecasts,'registration':bind(LOCK),'causal_features':m.plan_sha,'scenes':len(ids)})


def native():
    from official import BINDING,HARD_MAPPING,METRICS,load_cohort,load_mapping,official_rows

    predicted=read(ROOT/'exports.json')
    target=ROOT/'native'
    if not target.exists():
        with TemporaryDirectory(dir=ROOT) as tmp:
            stage=Path(tmp)/'native'
            cmd=[sys.executable,'-Bu','src/score_policies.py','--split','NAVHARD','--protocol','navhard','--workers','16','--output',str(stage)]
            for name,row in predicted['controls'].items():
                path=TASK/row['path']
                if bind(path)!=row:raise ValueError('Changed exact NavHard physical forecast')
                cmd+=['--predictions',f'{name}={path}']
            subprocess.run(cmd,cwd=TASK,check=True)
            stage.rename(target)
    baseline=B_ROOT/'native'
    paths={n:target for n in CONTROLS}
    paths[B]=baseline
    mapping_base=load_cohort(BINDING.read_bytes(),'NAVHARD')
    mapping=load_mapping(HARD_MAPPING.read_bytes(),mapping_base,mapping_base)
    scores={}
    authority={}
    for name,path in paths.items():
        accept=path/'complete.json'
        info=read(accept)
        if ((info['scenes'],info['groups'],info['protocol'],info['hard_mapping_sha256'],info['binding_sha256'])!=(
            5912,225,'navhard',digest(HARD_MAPPING),digest(BINDING)) or not info['full_split_covered']):
            raise ValueError('A closed-loop control was not measured on all official requests')
        expected=predicted['controls'][name]['sha256'] if name!=B else read(B_ROOT/'accepted.json')['forecast_sha256']
        if info['predictions'][name]['sha256']!=expected:raise ValueError('Inconsistent real deployment input')
        scores[name]=100*official_rows(path,info,name,set(mapping_base),mapping)
        doc=info['models'][name]
        if not np.allclose([doc[k] for k in METRICS],scores[name].mean(0),atol=1e-8,rtol=0):
            raise ValueError('Group-level native aggregation failed integrity check')
        authority[name]={'native':bind(accept),'native_policy':name,'forecast_sha256':expected,
                         'reported':{k:doc[k] for k in METRICS}}
    logs=pd.read_csv(baseline/B/'per-scene.csv.gz',dtype={'token':str},usecols=['log_name','token']).set_index('token').log_name
    names,ix,counts=np.unique([logs.loc[row].rsplit('_',2)[0] for row,_ in mapping],return_inverse=True,return_counts=True)
    if len(names)!=34:raise ValueError('Expected all original 34 recorded tracks')
    draws=np.random.default_rng(271509).multinomial(len(names),np.full(len(names),1/len(names)),size=10000)
    effects={}
    for a,b in ((B,PURE),(B,SINGLE),(B,HARD),(SINGLE,PURE),(HARD,PURE),(HARD,SINGLE)):
        d=scores[a]-scores[b]
        sums=np.stack([np.bincount(ix,weights=col) for col in d.T],axis=1)
        conf=np.quantile((draws@sums)/(draws@counts)[:,None],(.025,.975),axis=0).T
        effects[f'{a} minus {b}']={k:{'value':float(x),'ci95':ci.tolist()} for k,x,ci in zip(METRICS,d.mean(0),conf,strict=True)}
    unchanged(ROOT/'accepted.json',{'registered':bind(LOCK),'rows':5912,'groups':225,'recordings':34,
                                   'immutable_B_and_controls':authority,'paired_by_recording':effects})
    print(authority, effects, flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('prepare','export','score'))
    {'prepare':registration,'export':export,'score':native}[p.parse_args().phase]()
