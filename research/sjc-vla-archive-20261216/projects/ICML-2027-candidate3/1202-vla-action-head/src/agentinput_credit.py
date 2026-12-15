"""Reapply already-frozen action heads and history weights to current menus built from official AgentInput."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import numpy as np
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha
from credit_history_combine import key,family
from tracking_geometry import load_vocabulary

INPUT=ROOT/'cache/agentinput-inertia-v1'
SCORES=ROOT/'cache/agentinput-credit-scores-v1'
PRED=ROOT/'runs/agentinput-credit-v1'
PARAM=ROOT/'evidence/credit-history-v1/selection.json'


def rank_work(a):
    import credit_action_scores as exported
    exported.BASE=INPUT/a.split
    out=a.dsw_out if a.dsw_out else SCORES/a.split
    out.mkdir(parents=True,exist_ok=True)
    exported.part(SimpleNamespace(split='current',rank=a.rank,out=out,check=False))


def generate(a):
    target=SCORES/a.split;target.mkdir(parents=True,exist_ok=True)
    files=[];devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(set(devices))!=16 or len(devices)!=16:raise ValueError('The new official sensor panel requires 16 actual ranks')
    jobs=[]
    for r,d in enumerate(devices):
        log=(target/f'worker-{r:02d}.log').open('a')
        jobs.append((subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).resolve()),'scores','--split',a.split,'--rank',str(r)],
                   env={**os.environ,'CUDA_VISIBLE_DEVICES':d},stdout=log,stderr=subprocess.STDOUT),log))
    codes=[]
    for p,l in jobs:codes.append(p.wait());l.close()
    if any(codes):raise RuntimeError(f'AgentInput readout ranks failed {codes}')
    aggregate=[];names=None
    for r in range(16):
        p=target/f'rank-{r:02d}.npz';stamp=read(p.with_suffix('.json'))
        if sha(p)!=stamp['sha256']:raise ValueError('New sensor readout changed')
        with np.load(p) as z:
            aggregate.extend(z['index']);n=z['name'].tolist()
            if names is not None and names!=n:raise ValueError('Head order changed')
            names=n
        if r==0 and a.split=='TUNE-dev':
            local=ROOT/'evidence/agentinput-credit-dsw/rank-00.npz'
            with np.load(local) as dsw,np.load(p) as node:
                for col in ('name','token','ids','score'):np.testing.assert_array_equal(dsw[col],node[col])
        files.append(stamp['sha256'])
    if list(aggregate)!=list(range(len(aggregate))):raise ValueError('Missing response rows')
    atomic_json(target/'PASS.json',{'status':'PASS','rows':len(aggregate),'files':files,'names':names,
       'official_current':sha(INPUT/a.split/'current/PASS.json'),'choice_registration':sha(PARAM)})


def combine(a):
    source=SCORES/a.split;rc=read(source/'PASS.json');maskdir=INPUT/a.split/'strict-ec'
    if rc['status']!='PASS' or read(maskdir/'PASS.json')['status']!='PASS':raise ValueError('Missing standard-input guarantees')
    rules=read(PARAM)['choices'];out=PRED/a.split;out.mkdir(parents=True,exist_ok=True)
    with np.load(maskdir/'menu-ec.npz') as z:tokens=z['token'];ids=z['ids'];ec=z['ec'];has=z['has_reference'].astype(bool)
    if len(set(tokens))!=len(tokens) or not ec[~has].all():raise ValueError('Invalid official-input history mask')
    lookup={t:i for i,t in enumerate(tokens)};choices={}
    def label(name,b):return 'legal-credit-'+name+'-'+key(b)
    names=rc['names'];betas={k:sorted({0.,.005,rules[family(k)]['beta']}) for k in names}
    for n in names:
        for b in betas[n]:choices[label(n,b)]=[]
    order=[]
    for r,digest in enumerate(rc['files']):
        fp=source/f'rank-{r:02d}.npz'
        if sha(fp)!=digest:raise ValueError('Changed official-input action scores')
        with np.load(fp) as z:
            ix=z['index'];tok=z['token'];m=z['ids'];values=z['score'];np.testing.assert_array_equal(z['name'],names)
        sr=[lookup[t] for t in tok];np.testing.assert_array_equal(ids[sr],m)
        penalty=np.where(ec[sr],0.,np.log(.01))
        for j,n in enumerate(names):
            for b in betas[n]:
                aidx=(values[j].astype(np.float64)+b*penalty).argmax(1)
                choices[label(n,b)].extend(m[np.arange(len(m)),aidx].tolist())
        order.extend(tok.tolist())
    current=INPUT/a.split/'current/menu.npz'
    with np.load(current) as z:
        np.testing.assert_array_equal(order,z['token']);np.testing.assert_array_equal(choices[label('base',0)],z['chosen'])
    voc=load_vocabulary();spec=[]
    for k,c in choices.items():
        action=np.array(c,dtype=np.int16);f=out/(k+'.npz');tmp=f.with_suffix('.pending.npz')
        np.savez_compressed(tmp,token=order,action_id=action,poses=voc[action]);tmp.replace(f)
        spec.append({'name':k,'path':str(f),'interval':.1,'sha256':sha(f)})
    atomic_json(out/'policies.json',{'policies':spec})
    atomic_json(out/'PASS.json',{'status':'PASS','scope':a.split,'rows':len(tokens),'policies':len(spec),'weight_source':sha(PARAM),
               'native_current_acceptance':sha(INPUT/a.split/'current/PASS.json'),'strict_history_acceptance':sha(maskdir/'PASS.json'),
               'input_mask':sha(maskdir/'menu-ec.npz'),'beta_zero_replays':len(tokens)})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('scores','combine'));p.add_argument('--split',required=True,
             choices=('TUNE-dev','TUNE-confirmation','TEST','NAVHARD'));p.add_argument('--rank',type=int);p.add_argument('--dsw-out',type=Path);a=p.parse_args()
    if a.phase=='combine':combine(a)
    elif a.rank is not None:rank_work(a)
    else:generate(a)
