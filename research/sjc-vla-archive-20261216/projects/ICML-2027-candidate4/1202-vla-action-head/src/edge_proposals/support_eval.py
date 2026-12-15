"""Score frozen trajectory distributions with the matched critic transport comparators."""
import argparse
from pathlib import Path
import os
import numpy as np
import torch

from own_support import ARMS, BONES, CONTRACT, COPIES, EXTRA, READOUTS, ROOT, SEEDS, TASK, native, path, read, sha, tokens_for, verify_grid, write


def methods(group):
    return READOUTS if group=='main' else ('original',group)


def cohort(role,group):
    return ROOT/'evaluation'/group/role


def check_freeze(role,group):
    if role!='confirm':return
    frozen=read(ROOT/'design/freeze.json')
    if frozen['contract']!=sha(CONTRACT) or frozen['design_sha256']!=sha(cohort('design','main')/'summary.json'):
        raise ValueError('Core DESIGN evidence changed before CONFIRM')
    if group!='main':
        aux=read(cohort('design',group)/'summary.json')
        if aux['role']!='design' or aux['group']!=group:raise ValueError('Missing auxiliary DESIGN evidence')


def cell(role,bone,seed,group,smoke=False):
    stage='smoke' if smoke else role;folder=path(stage,bone,seed);fit=path('smoke' if smoke else 'fit',bone,seed)
    cap=read(folder/'complete.json');ts=tokens_for(role,smoke);head,_=verify_grid(bone,seed);head=head.value.cpu().eval()
    for name,field in [('actions.npz','actions_sha256'),('latent.npy','latent_sha256'),('original-logits.npy','logits_sha256')]:
        if sha(folder/name)!=cap[field]:raise ValueError('Frozen candidate shape or features changed')
    x=torch.from_numpy(np.load(folder/'latent.npy',mmap_mode='c'));original=np.load(folder/'original-logits.npy')
    with np.load(folder/'actions.npz') as z:
        if not np.array_equal(z['tokens'],ts):raise ValueError('Frozen student roster mismatch')
        poses=z['poses']
    out={}; ids={};proof={}
    with torch.inference_mode():
        for arm in methods(group):
            if arm=='original': logits=torch.tensor(original);proof[arm]=cap['weights_sha256']
            else:
                checkpoint=fit/'critics'/arm; rec=read(checkpoint/'complete.json');weights=checkpoint/'weights.pt'
                if rec['weights_sha256']!=sha(weights) or rec['generator_sha256']!=cap['weights_sha256']:raise ValueError('Mismatch between critic and generator')
                head.load_state_dict(torch.load(weights,weights_only=True,map_location='cpu'));proof[arm]=rec['weights_sha256']
                logits=torch.cat([head(t) for t in x.split(64)],dim=0)
            slot=logits.sigmoid().mean(-1).argmax(1).numpy();out[arm]=poses[np.arange(len(poses)),slot];ids[arm]=slot
    return out,ids,proof


def export(role,group,smoke):
    if not smoke:check_freeze(role,group)
    folder=ROOT/'smoke/evaluation' if smoke else cohort(role,group);folder.mkdir(parents=True,exist_ok=True)
    ts=tokens_for(role,smoke); names,values,choices,digests=[],[],{},{}
    for b,s in COPIES[:1] if smoke else COPIES:
        plans,ids,proof=cell(role,b,s,group,smoke)
        for arm in methods(group):
            name=f'{b}.{s}.{arm}';names.append(name);values.append(plans[arm]);choices[name]=ids[arm];digests[name]=proof[arm]
    file=folder/'commands.npz';np.savez(file,tokens=np.asarray(ts),candidate_ids=np.tile(names,(len(ts),1)),poses=np.stack(values,1))
    np.savez(folder/'choices.npz',**choices)
    write(folder/'commands.json',{'role':role,'group':group,'names':names,'rows':len(ts),'sha256':sha(file),'choices_sha256':sha(folder/'choices.npz'),
          'weights_sha256':digests,'contract':sha(CONTRACT),'smoke':smoke})


def summary(role,group):
    check_freeze(role,group);folder=cohort(role,group);proof=read(folder/'commands.json');names=proof['names'];ts=tokens_for(role)
    source=TASK/'runtime/corpus-raw/TRAIN';tokens=np.load(source/'token.npy').astype(str);log=np.load(source/'session.npy').astype(str)
    lookup=dict(zip(tokens,log,strict=True));g,ix,count=np.unique([lookup[t] for t in ts],return_inverse=True,return_counts=True)
    draws=np.random.default_rng(271021).integers(len(g),size=(10000,len(g)));den=count[draws].sum(1)
    def paired(v):
        totals=np.bincount(ix,weights=v,minlength=len(g));return [float(v.mean()),np.quantile(totals[draws].sum(1)/den,[.025,.975]).tolist()]
    values={}; native_hash={}
    for v,metric in [('v1','score'),('v2','score_no_ec')]:
        p=folder/v;r=read(p/'complete.json');tok=np.load(p/'tokens.npy');ids=np.load(p/'candidate_ids.npy');native_hash[v]=sha(p/'complete.json')
        if r['input_sha256']!=proof['sha256'] or proof['sha256']!=sha(folder/'commands.npz') or sha(p/'metrics.npy')!=r['files_sha256']['metrics.npy'] or not np.array_equal(ids,np.tile(names,(len(tok),1))) or not np.array_equal(tok,ts):raise ValueError('Mismatched native evaluation')
        raw=100*np.load(p/'metrics.npy')[:,:,r['metric_names'].index(metric)].astype(np.float64)
        values[v]={n:raw[:,j] for j,n in enumerate(names)}
    result={}; nomination={}
    for b in BONES:
        means={m:{v:np.mean([values[v][f'{b}.{s}.{m}'] for s in SEEDS],axis=0) for v in ('v1','v2')} for m in methods(group)}
        t={}
        for arm,vectors in means.items():
            arms={'v1':float(vectors['v1'].mean()),'v2':float(vectors['v2'].mean()),'by_seed':{str(s):[float(values[v][f'{b}.{s}.{arm}'].mean()) for v in ('v1','v2')] for s in SEEDS}}
            for baseline in ('original','soft-teacher','native-teacher','nearest-teacher','native-order-soft-values'):
                if baseline in means:
                    delta=[vectors[v]-means[baseline][v] for v in ('v1','v2')]; arms['minus_'+baseline]={'v1':paired(delta[0]),'v2':paired(delta[1]),'joint':paired(.5*(delta[0]+delta[1]))}
            t[arm]=arms
        result[b]=t;nomination[b]=max(methods(group),key=lambda m:t[m]['v1']+t[m]['v2'])
    doc={'role':role,'group':group,'rows':len(ts),'recordings':len(g),'result':result,'native_sha256':native_hash,'commands_sha256':proof['sha256'],'contract':sha(CONTRACT)}
    if group=='main':
        primary=[result[b]['native-student']['minus_native-teacher']['joint'] for b in BONES]
        doc['primary_direction_gate']=all(row[0]>0 for row in primary) and any(row[1][0]>0 for row in primary)
    write(folder/'summary.json',doc)
    if role=='design' and group=='main':
        write(ROOT/'design/freeze.json',{'nominated':nomination,'design_sha256':sha(folder/'summary.json'),'primary_critic_grid_sha256':sha(ROOT/'fit/critic-grid.json'),'contract':sha(CONTRACT)})
    print([(b,nomination[b],result[b][nomination[b]]['v1'],result[b][nomination[b]]['v2']) for b in BONES],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['export','v1','v2','report','smoke']);p.add_argument('--role',choices=['design','confirm'],default='design');p.add_argument('--group',choices=('main',*EXTRA),default='main');p.add_argument('--workers',type=int,default=32);p.add_argument('--threads',type=int,default=5);a=p.parse_args();torch.set_num_threads(a.threads)
    if a.phase=='export':export(a.role,a.group,False)
    elif a.phase=='smoke':export('fit','main',True)
    elif a.phase in ('v1','v2'):
        folder=cohort(a.role,a.group);native(folder/'commands.npz',folder/a.phase,a.phase,a.workers)
    else:summary(a.role,a.group)
