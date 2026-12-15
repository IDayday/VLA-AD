"""Compare direct conditional total value and factorized estimates, including the same frozen teacher model."""
import argparse
from datetime import datetime,timezone
import numpy as np
from hidden_value_control import MODES,SEEDS
from hidden_plan_train import STRENGTH
from hidden_plan_assess import RUN as PROB_RUN,OUT as PROB_OUT
from policy_credit_assess import actions,ground,measure,pair
from policy_credit_panel import BASE
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha

RUN=ROOT/'runs/hidden-value-fit-v1';OUT=ROOT/'evidence/hidden-value-control-v1'


def load(grid,mode,truth,field):
    out=[]
    for seed in SEEDS[:3]:
        d=grid/f'{mode}-s{seed}';p=d/'evaluation.npz'
        if sha(p)!=read(d/'PASS.json')['pred_sha']:raise ValueError('Unverified forecast')
        with np.load(p) as z:
            idx={i:j for j,i in enumerate(z['index'])};rows=[idx[i] for i in truth['index']]
            np.testing.assert_array_equal(z['token'][rows],truth['token']);out.append(z[field][rows])
    return np.stack(out)


def main(a):
    OUT.mkdir(parents=True,exist_ok=True);reg=OUT/'selection.json'
    if a.phase=='hold':
        saved=read(reg);stamp=OUT/'first-hold.json'
        if saved['grid']!=sha(RUN/'PASS.json'):raise ValueError('Changed total-value models')
        if not stamp.exists():atomic_json(stamp,{'utc':datetime.now(timezone.utc).isoformat(),'selection':sha(reg)})
    t=ground('val' if a.phase=='select' else 'hold')
    with np.load(BASE/'TRAIN/menu.npz') as z:b=z['base'][t['index']]
    q=measure(t,b.argmax(1)[None]);baseline={k:float(np.nanmean(v)) for k,v in q.items()};results={'base':q};points={};choice={}
    for mode in MODES:
        predictions=load(RUN,mode,t,'values')
        for i,method in enumerate(('direct','factor')):
            for ens in (False,True):
                k=mode+'/'+method+('-ensemble' if ens else '')
                delta=predictions[:,:,:,i]-b[None]
                if a.phase=='select':
                    curve=[]
                    for alpha in (0.,.1,.25,.5,1.):
                        val={m:float(np.nanmean(y)) for m,y in measure(t,actions(b,delta,alpha,ens)).items()}
                        curve.append({'alpha':alpha,'scores':val,'available':bool(val['v1']>=baseline['v1']-.002 and val['v2_noec']>=baseline['v2_noec']-.002)})
                    points[k]=curve;choice[k]=max((c for c in curve if c['available']),key=lambda c:(c['scores']['v2'],-c['alpha']))
                else:results[k]=measure(t,actions(b,delta,saved['choices'][k]['alpha'],ens))
    if a.phase=='select':
        strongest={s or 'single':max([k for k in choice if k.endswith('-ensemble')==bool(s)],key=lambda k:(choice[k]['scores']['v2'],-choice[k]['alpha'],k)) for s in ('','-ensemble')}
        record={'status':'PASS','grid':sha(RUN/'PASS.json'),'choices':choice,'curves':points,'strong':strongest,'rows':len(b)}
        if reg.exists() and read(reg)!=record:raise ValueError('Frozen validation results changed')
        if not reg.exists():atomic_json(reg,record)
        return
    prior=read(PROB_OUT/'selection.json');pairs={}
    for s in ('','-ensemble'):
        for probmode in ('self_row','teacher_row','soft_row'):
            k=probmode+s
            p=load(PROB_RUN,probmode,t,'probability')
            acts=actions(b,STRENGTH*p,prior['choices'][k]['alpha'],bool(s));results[k]=measure(t,acts)
            c=saved['strong'][s or 'single'];pairs[k+'__'+c]=pair(results[k],results[c],t['session'])
        for mode in MODES:
            a1=mode+'/direct'+s;a2=mode+'/factor'+s
            pairs[a1+'__'+a2]=pair(results[a1],results[a2],t['session'])
    atomic_json(OUT/'hold.json',{'status':'PASS','selection':sha(reg),'paired':pairs,'rows':len(b),'recordings':len(set(t['session'])),
                'scores':{k:{m:float(np.nanmean(v)) for m,v in metrics.items()} for k,metrics in results.items()}})
    print('held direct-value control',saved['strong'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('select','hold'));main(p.parse_args())
