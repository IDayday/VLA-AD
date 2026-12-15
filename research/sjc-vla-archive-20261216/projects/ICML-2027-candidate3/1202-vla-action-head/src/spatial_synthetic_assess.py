"""Select fixed real/synthetic operating points and test their held-out, source-paired driving effects."""
import argparse
from datetime import datetime,timezone
from pathlib import Path
import numpy as np

from pack_labels import atomic_json
from policy_credit_panel import BASE as REAL
from policy_credit_assess import actions,ground,measure,pair,LEVELS
from residual_panel import ROOT,read,sha
from spatial_synthetic_panel import BASE as SYN
from spatial_synthetic_train import ARMS,SEEDS


def inputs(role):
    t=ground(role)
    with np.load(REAL/'TRAIN/menu.npz') as z:base=z['base'][t['index']]
    f=SYN/'packed-00';r=read(f/'PASS.json')
    if r['metadata']!=sha(f/'data.npz'):raise ValueError('Changed synthetic outcomes')
    with np.load(f/'data.npz') as z:
        ix=np.flatnonzero(z['role']==role)
        syn={'index':ix,'token':z['uid'][ix],'session':z['session'][ix],'parent':z['parent'][ix],
             'metrics':z['metrics'][ix],'fields':z['fields'].tolist(),'base':z['base'][ix]}
    if len(ix)!=1536:raise ValueError('Incomplete fixed PDM population')
    return t,base,syn


def syn_measure(d,action):
    fields=d['fields'];q=d['metrics'][np.arange(len(d['index']))[None,:],action]
    return {m:q[:,:,j] for j,m in enumerate(fields)}


def get(direct,arm,t,syn):
    ensemble=[[],[]];seals=[]
    for seed in SEEDS:
        d=direct/f'{arm}-s{seed}';rc=read(d/'PASS.json');seals.append(sha(d/'PASS.json'))
        for j,(pop,ref) in enumerate([('real',t),('synthetic',syn)]):
            f=d/(pop+'.npz')
            if rc['predictions'][pop]!=sha(f):raise ValueError('Changed postfit estimates')
            with np.load(f) as z:
                index={row:k for k,row in enumerate(z['index'])}
                chosen=[index[i] for i in ref['index']]
                np.testing.assert_array_equal(z['token'][chosen],ref['token'])
                ensemble[j].append(z['delta'][chosen])
    return *map(np.stack,ensemble),seals


def means(records):return {k:float(np.nanmean(v)) for k,v in records.items()}


def run(a):
    out=ROOT/f'evidence/spatial-synthetic-readouts-{a.scale}-v1';out.mkdir(parents=True,exist_ok=True)
    reg=out/'selection.json'
    if a.phase=='hold':
        saved=read(reg)
        stamp=out/'first-hold.json'
        if not stamp.exists():atomic_json(stamp,{'utc':datetime.now(timezone.utc).isoformat(),'selection':sha(reg)})
    t,base,syn=inputs('val' if a.phase=='select' else 'hold')
    baseline=measure(t,base.argmax(1)[None]);b0=means(baseline)
    syn_base=syn_measure(syn,syn['base'].argmax(1)[None]);s0=means(syn_base)
    scores={'base':(baseline,syn_base)};choices={};paths=[];records={};curves={}
    sources={}
    for credit in ('noec','joint'):
        d=ROOT/f'runs/spatial-synthetic-fit-{a.scale}-{credit}-v1'
        if read(d/'PASS.json')['physical_ranks']!=16:raise ValueError('Incomplete multi-card fit')
        sources[credit]=sha(d/'PASS.json')
        for arm in ARMS:
            rd,sd,signatures=get(d,arm,t,syn)
            family=credit+'-'+arm
            for ensemble in (False,True):
                key=family+('-ensemble' if ensemble else '')
                if a.phase=='select':
                    points=[]
                    for alpha in LEVELS:
                        rx=measure(t,actions(base,rd,alpha,ensemble));sy=syn_measure(syn,actions(syn['base'],sd,alpha,ensemble))
                        r=means(rx);s=means(sy)
                        points.append({'alpha':alpha,'value':.6*r['v2']+.4*s['score_no_ec'],
                                       'valid':bool(r['v1']>=b0['v1']-.003 and r['v2_noec']>=b0['v2_noec']-.003),
                                       'real':r,'synthetic':s})
                    curves[key]=points
                    choices[key]=max((p for p in points if p['valid']),key=lambda p:(p['value'],-p['alpha']))
                else:
                    alpha=saved['choices'][key]['alpha']
                    rx=measure(t,actions(base,rd,alpha,ensemble));sy=syn_measure(syn,actions(syn['base'],sd,alpha,ensemble))
                    scores[key]=(rx,sy)
                    records[key]={'real':means(rx),'synthetic':means(sy),'alpha':alpha}
            if a.phase=='select':
                paths.append({'name':family,'seeds':list(SEEDS),'checkpoints':[str(d/f'{arm}-s{s}') for s in SEEDS],
                        'single_alpha':choices[family]['alpha'],'ensemble_alpha':choices[family+'-ensemble']['alpha']})
    if a.phase=='select':
        info={'status':'PASS','scale':a.scale,'fit_sources':sources,'real_baseline':b0,'synthetic_baseline':s0,
              'choices':choices,'curves':curves,'deployment':paths,'registration_sha':sha(ROOT/'notes/spatial-synthetic-fit.md'),
              'real':len(t['token']),'synthetic':len(syn['token'])}
        if reg.exists() and read(reg)!=info:raise ValueError('Frozen selection changed')
        if not reg.exists():atomic_json(reg,info)
        print('frozen',sha(reg),flush=True);return
    if saved['fit_sources']!=sources:raise ValueError('The fit grid changed after selection')
    tests={}
    for suff in ('','-ensemble'):
        comparisons=[('joint-synthetic_both','joint-extra_real'),('noec-synthetic_both','noec-extra_real'),
                  ('joint-synthetic_both','noec-synthetic_both'),('joint-synthetic_both','base'),
                  ('noec-synthetic_both','base'),('joint-synthetic_native','joint-extra_real'),
                  ('joint-synthetic_imitation','joint-extra_real'),('joint-extra_real','noec-extra_real')]
        for first,control in comparisons:
            k=first+suff;h=control if control=='base' else control+suff
            tests[k+'__'+h]={'real':pair(scores[k][0],scores[h][0],t['session']),'synthetic':pair(scores[k][1],scores[h][1],syn['session'])}
    atomic_json(out/'hold.json',{'status':'PASS','scale':a.scale,'selection':sha(reg),'results':records,'comparisons':tests,
        'baseline':{'real':b0,'synthetic':s0},'real_recordings':len(set(t['session'])),
        'synthetic_recordings':len(set(syn['session'])),'synthetic_parents':len(set(syn['parent'])),'real_rows':len(base),'synthetic_rows':len(syn['token'])})
    print(a.scale,'accepted real/synthetic held outcomes',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scale',choices=('small','full'),required=True);p.add_argument('phase',choices=('select','hold'));run(p.parse_args())
