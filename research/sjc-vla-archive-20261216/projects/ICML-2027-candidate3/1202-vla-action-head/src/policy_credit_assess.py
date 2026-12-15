"""Score fixed, independently selected commands with their true preceding decisions."""
import argparse
from datetime import datetime,timezone
from pathlib import Path
import numpy as np

from pack_labels import atomic_json
from policy_credit_panel import BASE
from policy_credit_train import RECIPES,SEEDS
from residual_panel import ROOT,read,sha

RUN=ROOT/'runs/policy-credit-train-v1'
OUT=ROOT/'evidence/policy-credit-v1'
LEVELS=(0.,.25,.5,1.)


def ground(role):
    src=BASE/'learning/feedback.npz'
    with np.load(src) as z:
        chosen=np.flatnonzero(z['role']==role)
        reverse=np.full(len(z['token']),-1,dtype=np.int32);reverse[chosen]=np.arange(len(chosen))
        use=np.isin(z['edges'][:,1],chosen);edge=reverse[z['edges'][use]]
        if (edge<0).any():raise ValueError('Holdout temporal graph is not closed by source')
        return {'index':chosen,'token':z['token'][chosen],'session':z['session'][chosen],
            'unary':z['unary'][chosen],'gate':z['gate'][chosen],'metrics':z['fields'][chosen],
            'fields':z['fields_order'].tolist(),'edge':edge,
            'ec':np.unpackbits(z['bits'][use],axis=1).reshape(-1,64,64),'source':sha(src)}


def deltas(recipe,table):
    forecast=[]
    for seed in SEEDS:
        directory=RUN/f'{recipe}-s{seed}';proof=read(directory/'PASS.json');path=directory/'evaluation.npz'
        if proof['pred_sha']!=sha(path) or proof['identity']['seed']!=seed:raise ValueError('Changed forecast')
        with np.load(path) as z:
            look={i:j for j,i in enumerate(z['index'])};rows=[look[i] for i in table['index']]
            if not np.array_equal(z['token'][rows],table['token']):raise ValueError('Policy-output token mismatch')
            forecast.append(z['delta'][rows])
    return np.stack(forecast)


def actions(base,diff,alpha,ensemble):
    change=diff.mean(0,keepdims=True) if ensemble else diff
    return (base[None]+alpha*change).argmax(-1)


def measure(table,ids):
    n=len(table['index']);scene=np.arange(n)[None,:]
    q=table['unary'][scene,ids];g=table['gate'][scene,ids];comp=table['metrics'][scene,ids]
    v1=q[:,:,0];nonec=q[:,:,1];full=nonec.astype(np.float64).copy()
    i,j=table['edge'].T
    ec=table['ec'][np.arange(len(j))[None,:],ids[:,i],ids[:,j]].astype(np.float64)
    full[:,j]=.875*nonec[:,j]+.125*g[:,j]*ec
    result={'v1':v1,'v2':full,'v2_noec':nonec,'gate':g}
    for k in ('no_at_fault_collisions','drivable_area_compliance','time_to_collision_within_bound','ego_progress'):
        result[k]=comp[:,:,table['fields'].index(k)]
    all_ec=np.full(full.shape,np.nan);all_ec[:,j]=ec;result['two_frame_extended_comfort']=all_ec
    return result


def pair(a,b,sessions):
    result={}
    for name in a:
        l=a[name];r=b[name]
        ok=np.isfinite(l[0])&np.isfinite(r[0])
        if not ok.any():continue
        x=l[:,ok].astype(float);y=r[:,ok].astype(float)
        if x.shape[0]!=y.shape[0]:
            if x.shape[0]==1:x=np.repeat(x,y.shape[0],axis=0)
            else:y=np.repeat(y,x.shape[0],axis=0)
        unit,idx=np.unique(sessions[ok],return_inverse=True)
        delta=(x-y).mean(0);sums=np.bincount(idx,weights=delta);n=np.bincount(idx)
        pick=np.random.default_rng(20261202).integers(len(unit),size=(4000,len(unit)))
        boot=sums[pick].sum(1)/n[pick].sum(1)
        result[name]={'arm':float(x.mean()),'control':float(y.mean()),'difference':float(delta.mean()),
              'ci95':np.quantile(boot,[.025,.975]).tolist(),'eligible':int(ok.sum()),'seeds':(x-y).mean(1).tolist()}
    return result


def run(a):
    OUT.mkdir(parents=True,exist_ok=True)
    r0=read(RUN/'wave-1-PASS.json');r1=read(RUN/'wave-2-PASS.json')
    if r0['status']!='PASS' or r1['status']!='PASS':raise ValueError('Missing paired model fits')
    freeze=OUT/'selection.json'
    if a.phase=='hold':
        saved=read(freeze)
        if saved['sources']!=[sha(RUN/'wave-1-PASS.json'),sha(RUN/'wave-2-PASS.json')]:raise ValueError('Changed fitted grid')
        stamp=OUT/'first-hold-access.json'
        if not stamp.exists():atomic_json(stamp,{'opened_utc':datetime.now(timezone.utc).isoformat(),'selection_sha256':sha(freeze)})
    t=ground('val' if a.phase=='select' else 'hold')
    with np.load(BASE/'TRAIN/menu.npz') as z:base=z['base'][t['index']]
    baseline=np.broadcast_to(base.argmax(1)[None],(3,len(base)));initial=measure(t,baseline)
    basevals={k:float(np.nanmean(v)) for k,v in initial.items()}
    if a.phase=='select':
        points={};winning={}
        for recipe in RECIPES:
            values=deltas(recipe,t)
            for ens in (False,True):
                k=recipe+('-ensemble' if ens else '')
                results=[]
                for alpha in LEVELS:
                    action=actions(base,values,alpha,ens)
                    scores={m:float(np.nanmean(v)) for m,v in measure(t,action).items()}
                    valid=scores['v1']>=basevals['v1']-.002 and scores['v2_noec']>=basevals['v2_noec']-.002
                    results.append({'alpha':alpha,'scores':scores,'valid':bool(valid)})
                points[k]=results;selected=max((v for v in results if v['valid']),key=lambda v:(v['scores']['v2'],-v['alpha']))
                winning[k]=selected
        controls={}
        for suffix in ('','-ensemble'):
            choices=[r+suffix for r in RECIPES if r!='joint']
            controls['strongest'+suffix]=max(choices,key=lambda k:(winning[k]['scores']['v2'],-winning[k]['alpha'],k))
        record={'status':'PASS','selection_role':'val','observations':len(base),'adjacencies':len(t['edge']),
          'recordings':len(set(t['session'])),'sources':[sha(RUN/'wave-1-PASS.json'),sha(RUN/'wave-2-PASS.json')],
          'native_sha256':t['source'],'points':points,'winner':winning,'controls':controls,'base':basevals}
        if freeze.exists() and read(freeze)!=record:raise ValueError('Conflicting validation selection')
        if not freeze.exists():atomic_json(freeze,record)
        print('fixed',sha(freeze),controls,flush=True);return
    if saved['native_sha256']!=t['source']:raise ValueError('Ground truth changed after validation')
    policies={'base':initial};all_ids={'base':baseline};choices={}
    for recipe in RECIPES:
        values=deltas(recipe,t)
        for ens in (False,True):
            k=recipe+('-ensemble' if ens else '')
            choice=actions(base,values,saved['winner'][k]['alpha'],ens)
            policies[k]=measure(t,choice);all_ids[k]=choice
            choices[k]={'mean_change_fraction':float((choice!=baseline[:len(choice)]).mean()),
                        'validation_alpha':saved['winner'][k]['alpha']}
    contrasts={}
    for suffix in ('','-ensemble'):
        for ctrl in [saved['controls']['strongest'+suffix],'base','incoming'+suffix,'incoming2'+suffix,'outgoing'+suffix,'noec'+suffix,'slot'+suffix]:
            contrasts['joint'+suffix+'__'+ctrl]=pair(policies['joint'+suffix],policies[ctrl],t['session'])
    prim=contrasts['joint__'+saved['controls']['strongest']]
    against=contrasts['joint__base']
    pass_rule=bool(prim['v2']['difference']>=.0025 and prim['v2']['ci95'][0]>0 and against['v2']['difference']>=.003
                  and against['v1']['difference']>=-.002 and against['v2_noec']['difference']>=-.002)
    dest=OUT/'hold.json'
    atomic_json(dest,{'status':'PASS','research_pass':pass_rule,'observations':len(base),'recordings':len(set(t['session'])),
         'adjacencies':len(t['edge']),'selection_sha256':sha(freeze),'strong_comparator':saved['controls'],
         'by_policy':{k:{m:float(np.nanmean(v)) for m,v in row.items()} for k,row in policies.items()},
         'paired':contrasts,'changed':choices,'subpopulation':'TRAIN-derived held-out sources for the newly fitted readout'})
    np.savez_compressed(OUT/'hold-actions.npz',token=t['token'],**all_ids)
    print('hold',pass_rule,prim['v2'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('select','hold'));run(p.parse_args())
