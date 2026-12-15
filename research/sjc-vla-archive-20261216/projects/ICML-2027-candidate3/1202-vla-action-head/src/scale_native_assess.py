"""Select a single registered operating point per target on original source-disjoint validation logs."""
import argparse
from datetime import datetime,timezone
import numpy as np
from pack_labels import atomic_json
from policy_credit_assess import ground,measure,actions,LEVELS,pair
from policy_credit_panel import BASE
from residual_panel import ROOT,read,sha
from scale_native_train import RECIPES,SEEDS


def run(a):
    fit=ROOT/f'runs/scale-native-{a.scale}-v1';out=ROOT/f'evidence/scale-native-{a.scale}-v1'
    out.mkdir(parents=True,exist_ok=True);selection=out/'selection.json'
    if read(fit/'PASS.json')['ranks']!=16:raise ValueError('Missing frozen grid')
    if a.phase=='hold':
        saved=read(selection);stamp=out/'first-hold.json'
        if saved['grid']!=sha(fit/'PASS.json'):raise ValueError('Grid changed since model selection')
        if not stamp.exists():atomic_json(stamp,{'utc':datetime.now(timezone.utc).isoformat(),'selection':sha(selection)})
    t=ground('val' if a.phase=='select' else 'hold')
    with np.load(BASE/'TRAIN/menu.npz') as z:base=z['base'][t['index']]
    origin=measure(t,base.argmax(1)[None]);b={k:float(np.nanmean(v)) for k,v in origin.items()}
    points={};choices={};deploy=[];groups={'base':origin}
    for kind in RECIPES:
        estimates=[];dirs=[]
        for seed in SEEDS:
            d=fit/f'{kind}-s{seed}';p=d/'evaluation.npz'
            if sha(p)!=read(d/'PASS.json')['pred_sha']:raise ValueError('Training forecast changed')
            with np.load(p) as z:
                lookup={i:j for j,i in enumerate(z['index'])};ix=[lookup[i] for i in t['index']]
                np.testing.assert_array_equal(z['token'][ix],t['token']);estimates.append(z['delta'][ix])
            dirs.append(str(d))
        values=np.stack(estimates)
        for ensemble in (False,True):
            k=kind+('-ensemble' if ensemble else '')
            if a.phase=='select':
                curve=[]
                for alpha in LEVELS:
                    metrics={m:float(np.nanmean(v)) for m,v in measure(t,actions(base,values,alpha,ensemble)).items()}
                    target=metrics['v1'] if kind=='v1' else metrics['v2'] if kind=='v2' else .4*metrics['v1']+.6*metrics['v2']
                    valid=kind=='v1' or (metrics['v1']>=b['v1']-.003 and metrics['v2_noec']>=b['v2_noec']-.003)
                    curve.append({'alpha':alpha,'metrics':metrics,'value':target,'valid':bool(valid)})
                points[k]=curve;choices[k]=max((r for r in curve if r['valid']),key=lambda r:(r['value'],-r['alpha']))
            else:groups[k]=measure(t,actions(base,values,saved['choices'][k]['alpha'],ensemble))
        if a.phase=='select':
            deploy.append({'name':kind,'seeds':list(SEEDS),'checkpoints':dirs,'single_alpha':choices[kind]['alpha'],'ensemble_alpha':choices[kind+'-ensemble']['alpha']})
    if a.phase=='select':
        result={'status':'PASS','scale':a.scale,'grid':sha(fit/'PASS.json'),'choices':choices,'points':points,'deployment':deploy,'base':b}
        if selection.exists() and read(selection)!=result:raise ValueError('Changed frozen selections')
        if not selection.exists():atomic_json(selection,result)
    else:
        tests={k:pair(v,origin,t['session']) for k,v in groups.items() if k!='base'}
        tests['joint__noec']=pair(groups['joint'],groups['noec'],t['session'])
        tests['joint-ensemble__noec-ensemble']=pair(groups['joint-ensemble'],groups['noec-ensemble'],t['session'])
        atomic_json(out/'hold.json',{'status':'PASS','selection':sha(selection),'results':tests,'rows':len(base),'sessions':len(set(t['session']))})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scale',choices=('small','full'),required=True);p.add_argument('phase',choices=('select','hold'));run(p.parse_args())
