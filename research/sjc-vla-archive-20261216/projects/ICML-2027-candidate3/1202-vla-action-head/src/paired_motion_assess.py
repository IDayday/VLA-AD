"""Freeze the risk/reward operating points on validation and score the chosen actions once on holdout."""
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score

from pack_labels import atomic_json
from residual_panel import BASE,ROOT,read,sha

SEEDS=(1202,1203,1204,1205)
LAMBDA=(0.,.05,.1,.2,.35,.5,.75,1.,1.5,2.,4.,8.,16.)
MARGIN=(0.,.002,.005,.01,.02,.04)
CAPS=(.01,.02,.04)
CENTER=84
STUDY=ROOT/'runs/paired-motion-study-v1'
DEFAULT=ROOT/'evidence/paired-motion-study-v1'
DATA=BASE/'learning/supervision.npz'


def pick(a,ids):
    """One actual native endpoint for each seed and scene."""
    return a[np.arange(len(a))[None,:],ids]


def outcomes(table,choice,base=CENTER):
    g=table['g'];s=table['score']
    h=g[:,base][None,:]&~pick(g,choice)
    rescued=~g[:,base][None,:]&pick(g,choice)
    return {'score':pick(s,choice),'v1':pick(table['v1'],choice),'v2':pick(table['v2'],choice),
            'harm':h,'rescue':rescued,'changed':choice!=base,'progress_v1':pick(table['p1'],choice),
            'progress_v2':pick(table['p2'],choice)}


def source(data,role):
    with np.load(data) as z:
        idx=np.flatnonzero(z['role']==role)
        # For alternate reference archives, source indices identify the corresponding original TRAIN rows.
        keyed=z['indices'][idx] if 'indices' in z.files else idx
        cols=z['outcome_columns'];fields=z['fields'].tolist()
        x=z['native'][idx]
        return {'index':keyed,'token':z['token'][idx],'session':z['session'][idx],'g':z['gate'][idx,:,0].astype(bool),
            'score':x[:,:,cols].mean(-1),'v1':x[:,:,cols[0]],'v2':x[:,:,cols[1]],
            'p1':x[:,:,fields.index('v1.1/ego_progress')],'p2':x[:,:,fields.index('v2.2/ego_progress')]}


def predictions(study,method,idx,ref=CENTER):
    arrays={}
    for seed in SEEDS:
        path=study/f'{method}-s{seed}'/f'reference-{ref}.npz'
        r=read(path.parent/'PASS.json')
        expected=next(k['sha256'] for k in r['forecasts'] if k['reference']==ref)
        if sha(path)!=expected:raise ValueError('Model responses changed')
        with np.load(path) as z:
            lookup={i:j for j,i in enumerate(z['indices'])}
            sel=[lookup[i] for i in idx]
            for key in z.files:
                if key!='indices':arrays.setdefault(key,[]).append(z[key][sel])
    return {k:np.stack(a) for k,a in arrays.items()}


def definitions():
    # All primary opponents have access to the original paired outcome supervision during fitting.
    masks={}
    for recipe in ('endpoint','cut','bern','shuffle'):
        for readout in (('joint','free','flow','joint_flow','plain_flow','absolute','independent','lower','upper','utility','expert','best')
                        if recipe!='shuffle' else ('joint','free','flow','cut')):
            masks[recipe+'/'+readout]=(recipe,readout)
    masks['cut/cut']=('cut','cut')
    masks['bern/bern']=('bern','bern')
    return masks


def choices(pred,kind,work,base=CENTER):
    if work.get('keep'):
        return np.full(pred['q'].shape[:2],base,dtype=np.int16)
    if 'constant' in work:
        return np.full(pred['q'].shape[:2],work['constant'],dtype=np.int16)
    if kind in ('expert','best'):
        return pred[kind].argmax(-1).astype(np.int16)
    if kind=='utility':h=0.
    elif kind=='joint_flow':h=.5*(pred['joint']+pred['flow'])
    else:h=pred[kind]
    q=pred['q']-work['lambda']*h
    ids=q.argmax(-1)
    highest=np.take_along_axis(q,ids[:,:,None],-1)[:,:,0]
    return np.where(highest-q[:,:,base]>work['margin'],ids,base).astype(np.int16)


def val_points(pred,kind,t):
    if kind in ('expert','best'):
        candidate=choices(pred,kind,{})
        yield {},candidate
        return
    if kind=='utility':risk=0.
    elif kind=='joint_flow':risk=.5*(pred['joint']+pred['flow'])
    else:risk=pred[kind]
    for penalty in ((0.,) if kind=='utility' else LAMBDA):
        utility=pred['q']-penalty*risk
        idx=utility.argmax(-1)
        diff=np.take_along_axis(utility,idx[:,:,None],-1)[:,:,0]-utility[:,:,CENTER]
        for margin in MARGIN:
            yield {'lambda':penalty,'margin':margin},np.where(diff>margin,idx,CENTER)


def small_values(t,ids):
    h=t['g'][:,CENTER][None,:]&~pick(t['g'],ids)
    return float(pick(t['score'],ids).mean()),float(h.mean())


def label_for(r):
    return r['method']


def groups():
    keys=definitions()
    allowed=[k for k in keys if not k.startswith('shuffle')]
    marginal=['no_change','constant']+[k for k in allowed if k.split('/')[1] in ('utility','expert','best','absolute','independent','lower','upper')]
    direct=[k for k in allowed if k.split('/')[1] in ('joint','free')]
    flow=[k for k in allowed if k.split('/')[1] in ('flow','joint_flow','plain_flow')]
    return {'marginal':marginal,'endpoint':direct,'paired':direct+flow,'local_flow':flow,
            'structured':['cut/cut'],'generative':['bern/bern'],'joint_or_generative':direct+['bern/bern'],
            'shuffled':[k for k in keys if k.startswith('shuffle')],'original':['no_change']}


def select(study,data,out):
    t=source(data,'val')
    zeros=np.full((len(SEEDS),len(t['index'])),CENTER)
    score,harm=small_values(t,zeros)
    baseline={'work':{'keep':True},'score':score,'harm':harm}
    levels={str(cap):{'no_change':dict(baseline,method='no_change')} for cap in CAPS}
    def consider(candidate,setting,ids):
        s,h=small_values(t,ids)
        for cap in CAPS:
            if h>cap+1e-12:continue
            section=levels[str(cap)]
            prior=section.get(candidate)
            if prior is None or (s,-h)>(prior['score'],-prior['harm']):
                section[candidate]={'method':candidate,'work':setting,'score':s,'harm':h}
    # An abstaining policy is a feasible member of every family.
    for cap in CAPS:
        for name in ['constant',*definitions()]:
            levels[str(cap)][name]=dict(baseline,method=name)
    for action in range(169):
        consider('constant',{'constant':action},np.full_like(zeros,action))
    for recipe in ('cut','bern','endpoint','shuffle'):
        pred=predictions(study,recipe,t['index'])
        for name,(job,kind) in definitions().items():
            if job==recipe:
                for setting,ids in val_points(pred,kind,t):
                    consider(name,setting,ids)
    frozen={}
    for cap,section in levels.items():
        frozen[cap]={group:max((section[m] for m in names),key=lambda item:(item['score'],-item['harm'],item['method']))
                       for group,names in groups().items()}
    record={'status':'PASS','phase':'validation_only','data_sha256':sha(data),'study_identity':sha(study/'PASS.json'),
            'validation_rows':len(t['index']),'validation_sessions':len(set(t['session'])),
            'score':'equally weighted native v1 and v2 without EC, scale 0-1','operating_points':levels,'groups':frozen}
    out.mkdir(parents=True,exist_ok=True)
    path=out/'selection.json'
    if path.exists() and read(path)!=record:raise ValueError('An incompatible validation rule exists')
    if not path.exists():atomic_json(path,record)
    print(len(t['index']),sha(path),flush=True)


def paired(a,b,session):
    _,ix=np.unique(session,return_inverse=True);n=int(ix.max())+1
    rng=np.random.default_rng(20261202);counts=np.bincount(ix,minlength=n)
    sample=rng.integers(n,size=(4000,n));den=counts[sample].sum(1);result={}
    for metric,x in a.items():
        z=x.astype(np.float64)-b[metric].astype(np.float64)
        grouped=np.bincount(ix,weights=z.mean(0),minlength=n)
        diff=grouped[sample].sum(1)/den
        result[metric]={'arm':float(x.mean()),'control':float(b[metric].mean()),'difference':float(z.mean()),
                 'ci95':np.quantile(diff,[.025,.975]).tolist(),'seed_differences':z.mean(1).tolist()}
    return result


def assess(study,data,out,freeze,tag,verify_original):
    if not freeze.is_file():raise ValueError('A validation freeze is required before access to the held-out outcomes')
    contract=read(freeze)
    if verify_original and (contract['data_sha256']!=sha(data) or contract['study_identity']!=sha(study/'PASS.json')):
        raise ValueError('Original predictions, validation or target data changed')
    from datetime import datetime,timezone
    to=out/tag;to.mkdir(parents=True,exist_ok=True)
    access=to/'first-access.json'
    if not access.exists():atomic_json(access,{'opened_utc':datetime.now(timezone.utc).isoformat(),'freeze_sha256':sha(freeze)})
    t=source(data,'hold')
    if len(t['index'])!=1280 or len(set(t['session']))!=20:
        raise ValueError('Wrong holdout observations or recording count')
    spec=definitions();forecasts={};summary={};identities={}
    def get(recipe):
        if recipe not in forecasts:forecasts[recipe]=predictions(study,recipe,t['index'])
        return forecasts[recipe]
    for cap,groupset in contract['groups'].items():
        policies={};setting={}
        for k,op in groupset.items():
            name=op['method'];work=op['work']
            if work.get('keep') or 'constant' in work:
                selected=np.full((len(SEEDS),len(t['index'])),work.get('constant',CENTER),dtype=np.int16)
            else:
                recipe,kind=spec[name];selected=choices(get(recipe),kind,work)
            identities[cap+'-'+k]=selected;policies[k]=outcomes(t,selected);setting[k]=[name,work]
        result={}
        for arm,ctrl in [('paired','marginal'),('paired','original'),('local_flow','endpoint'),
                          ('structured','joint_or_generative'),('structured','original'),('generative','endpoint'),
                          ('shuffled','endpoint')]:
            result[arm+'__'+ctrl]=paired(policies[arm],policies[ctrl],t['session'])
        summary[cap]={'operating_points':setting,'comparisons':result}
    diagnostics={}
    target=(t['g'][:,CENTER,None]&~t['g'])
    for recipe,k in [('cut','cut'),('bern','bern'),('endpoint','joint'),('endpoint','free'),
                     ('endpoint','independent'),('endpoint','flow')]:
        x=get(recipe)[k]
        mask=np.arange(169)!=CENTER
        fields=[]
        for y in x:
            p=y[:,mask].ravel();h=target[:,mask].ravel()
            fields.append({'brier':float(np.square(h.astype(float)-p).mean()),
                           'AP':float(average_precision_score(h,p)) if np.any(h) else None})
        diagnostics[recipe+'/'+k]=fields
    chosen=summary['0.02']['comparisons']
    one=chosen['paired__marginal'];base=chosen['paired__original']
    extra=chosen['structured__joint_or_generative']
    def passes(row):
        return bool(row['score']['difference']>=.0035 and row['score']['ci95'][0]>0 and
                    row['harm']['arm']<=.03 and row['harm']['difference']<=.005)
    report={'status':'PASS','phase':tag,'frozen':sha(freeze),'rows':len(t['index']),'recordings':len(set(t['session'])),
        'truth_sha256':sha(data),'forecasts_sha256':sha(study/'PASS.json'),'caps':summary,'harm_diagnostics':diagnostics,
        'baseline_score':float(t['score'][:,CENTER].mean()),'baseline_compliance':float(t['g'][:,CENTER].mean()),
        'nearby_oracle_gain':float((t['score'].max(1)-t['score'][:,CENTER]).mean()),
        'paired_admission':passes(one) and base['score']['difference']>=.005 and min(base[v]['difference'] for v in ('v1','v2'))>0,
        'structured_admission':passes(extra)}
    atomic_json(to/'summary.json',report)
    np.savez_compressed(to/'selected.npz',token=t['token'],**identities)
    print(tag,report['paired_admission'],report['structured_admission'],one['score'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['select','hold'])
    p.add_argument('--study',type=Path,default=STUDY);p.add_argument('--data',type=Path,default=DATA)
    p.add_argument('--out',type=Path,default=DEFAULT);p.add_argument('--freeze',type=Path)
    p.add_argument('--tag',default='original-hold');p.add_argument('--alternate',action='store_true')
    a=p.parse_args()
    if a.phase=='select':select(a.study,a.data,a.out)
    else:assess(a.study,a.data,a.out,a.freeze or a.out/'selection.json',a.tag,not a.alternate)
