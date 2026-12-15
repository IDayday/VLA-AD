"""Report the registered weight-specific native readouts under both official benchmark versions."""
import argparse
from datetime import datetime,timezone
import sys
import numpy as np
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha
from scale_native_train import RECIPES,SEEDS
sys.path.insert(0,str(ROOT/'src/native'))
import paired_native as paired


def run(scale,split):
    q=ROOT/f'evidence/native/scale-native-{scale}-v1'/split;tested=read(q/'PASS.json')
    sel=ROOT/f'evidence/scale-native-{scale}-v1/selection.json';spec=read(sel)
    if tested['status']!='PASS' or spec['status']!='PASS':raise ValueError('Incomplete target or unlocked weights')
    out=ROOT/f'results/scale-native-{scale}-v1'/split;out.mkdir(parents=True,exist_ok=True)
    opened=out/'first-analysis.json'
    if not opened.exists():atomic_json(opened,{'utc':datetime.now(timezone.utc).isoformat(),'selection':sha(sel),'source':sha(q/'PASS.json')})
    scope={'TUNE-dev':'tune-dev','TUNE-confirmation':'tune-confirmation','NAVHARD':'navhard','TEST':'navtest'}[split]
    res={}
    for v in tested['versions']:
        sp,tokens,cases,mapping,sessions,roster=paired.cohort(scope,v)
        fields=paired.score.V1_FIELDS if v=='v1.1' else paired.score.V2_FIELDS
        targets=list(fields) if mapping is None else [*fields,'stage_one','stage_two']
        wh=[sessions[t] for t in tokens] if mapping is None else [f'{t}/{p}' for t,p in mapping]
        names=['scaled-base']+[f'scaled-{k}-{tail}' for k in RECIPES for tail in [*(f's{s}' for s in SEEDS),'ensemble']]
        arrays={s['name']:paired.decode(s,tokens,cases,mapping,fields) for s in paired.native_rows(q/v,names,sp,v,tokens)}
        groups={'base':[arrays['scaled-base']]}
        for k in RECIPES:
            groups[k]=[arrays[f'scaled-{k}-s{s}'] for s in SEEDS];groups[k+'-ensemble']=[arrays['scaled-'+k+'-ensemble']]
        means={k:float(np.asarray(x)[:,:,targets.index('score')].mean()) for k,x in groups.items()}
        tests={}
        pairs=[(k,'base') for k in groups if k!='base']+[('joint','noec'),('joint-ensemble','noec-ensemble')]
        for a,b in pairs:
            raw=paired.contrasts(groups[a],groups[b],wh,targets,4000,20261202)
            tests[a+'__'+b]={m:{('control' if i=='IL' else 'control_each_stream' if i=='IL_each_stream' else i):v for i,v in row.items()} for m,row in raw.items()}
        res[v]={'group_means':means,'paired':tests,'individual_scores':{k:float(d[:,targets.index('score')].mean()) for k,d in arrays.items()},
                'observations':len(tokens),'clusters':len(set(wh)),'roster':roster}
        print(scale,split,v,{k:round(100*m,3) for k,m in means.items() if k=='base' or k.endswith('-ensemble')},flush=True)
    atomic_json(out/'summary.json',{'status':'PASS','scale':scale,'split':split,'selection':sha(sel),'results':res})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scale',required=True,choices=('small','full'));p.add_argument('--split',required=True)
    a=p.parse_args();run(a.scale,a.split)
