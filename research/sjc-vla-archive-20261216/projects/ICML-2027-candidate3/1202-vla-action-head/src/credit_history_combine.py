"""Apply identical observation-only history penalties to the original and six fitted driving readouts."""
import argparse
from pathlib import Path
import numpy as np

from credit_action_scores import CACHE
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha
from tracking_geometry import load_vocabulary

GRID=(0.,.001,.0025,.005,.01,.02,.04,.08,.15,1.)
PATHS=ROOT/'runs/credit-history-v1'
SELECT=ROOT/'evidence/credit-history-v1/selection.json'


def key(beta):return f'b{round(beta*10000):05d}'
def label(name,beta):return 'hcredit-'+name+'-'+key(beta)
def maskdir(split):
    return ROOT/'cache/credit_inertia'/('' if split=='TUNE-dev' else 'formal')/split/'strict-ec'
def family(name):return name.rsplit('-s',1)[0] if '-s' in name else name


def produce(a):
    source=CACHE/a.split
    receipt=read(source/'PASS.json')
    if receipt['outcome_access'] or receipt['split']!=a.split:raise ValueError('Wrong observational VLA export')
    mdir=maskdir(a.split);mp=mdir/'menu-ec.npz';proof=read(mdir/'PASS.json')
    if proof.get('status')!='PASS':raise ValueError('Unverified prior-plan comparator')
    with np.load(mp) as z:
        tok=z['token'];ids=z['ids'];ec=z['ec'];has=z['has_reference'].astype(bool);prev=z['previous_action_id']
    if ec.shape!=ids.shape or ids.shape!=(len(tok),64) or not ec[~has].all() or (prev[~has]!=-1).any():raise ValueError('Malformed history EC mask')
    lookup={t:i for i,t in enumerate(tok)}
    if len(lookup)!=len(tok) or len(tok)!=receipt['rows']:raise ValueError('History does not cover request population')
    out=PATHS/a.split;out.mkdir(parents=True,exist_ok=True)
    chosen={} if a.split=='TUNE-dev' else read(SELECT)['choices'];plans={}
    for name in receipt['names']:
        if a.split=='TUNE-dev':points=GRID
        else:points=sorted({0.,.005,chosen[family(name)]['beta']})
        plans[name]=points
    order=[];prediction={label(k,b):[] for k,v in plans.items() for b in v}
    for r,digest in enumerate(receipt['files']):
        fp=source/f'rank-{r:02d}.npz'
        if sha(fp)!=digest:raise ValueError('Changed per-action predictions')
        with np.load(fp) as z:
            names=z['name'].tolist();tokens=z['token'];mm=z['ids'];values=z['score']
            if names!=receipt['names']:raise ValueError('Unknown readout')
        where=np.array([lookup[t] for t in tokens]);prior_ids=ids[where]
        if np.array_equal(prior_ids,mm):aligned=ec[where]
        else:
            idx=np.argsort(prior_ids,axis=1)
            sids=np.take_along_axis(prior_ids,idx,axis=1)
            np.testing.assert_array_equal(np.sort(mm,axis=1),sids)
            pos=np.argsort(np.argsort(mm,axis=1),axis=1)
            aligned=np.take_along_axis(np.take_along_axis(ec[where],idx,axis=1),pos,axis=1)
        penalty=np.where(aligned,0.,np.log(.01)).astype(np.float64)
        for i,n in enumerate(names):
            for b in plans[n]:
                val=values[i].astype(np.float64)+b*penalty
                pick=mm[np.arange(len(mm)),val.argmax(1)]
                prediction[label(n,b)].extend(pick.tolist())
        order.extend(tokens.tolist())
    if len(set(order))!=len(tok):raise ValueError('Missing or duplicate predictions')
    menu=load_vocabulary();roster=[];equal_sources={}
    for name,seq in prediction.items():
        path=out/(name+'.npz');tmp=path.with_suffix('.pending.npz');cmd=np.asarray(seq,dtype=np.int16)
        np.savez_compressed(tmp,token=order,action_id=cmd,poses=menu[cmd].astype(np.float32));tmp.replace(path)
        roster.append({'name':name,'path':str(path),'interval':.1,'sha256':sha(path)})
        if a.split=='TUNE-dev' and name.endswith('-'+key(0)):
            fam=name[len('hcredit-'):-(len(key(0))+1)]
            old=ROOT/'runs/policy-credit-real-v1/TUNE-dev'/('credit-'+fam+'.npz')
            with np.load(old) as z:
                np.testing.assert_array_equal(order,z['token']);np.testing.assert_array_equal(cmd,z['action_id'])
            equal_sources[name]=sha(old)
    atomic_json(out/'policies.json',{'policies':roster})
    atomic_json(out/'PASS.json',{'status':'PASS','scope':a.split,'rows':len(order),'policies':len(roster),'scores':sha(source/'PASS.json'),
             'history_mask':sha(mp),'history_acceptance':sha(mdir/'PASS.json'),'no_reference':int((~has).sum()),
             'validation_rule':None if a.split=='TUNE-dev' else sha(SELECT),'native_beta_zero_replays':equal_sources})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--split',required=True,choices=('TUNE-dev','TUNE-confirmation','TEST','NAVHARD'))
    produce(p.parse_args())
