"""Open a pre-registered completed co-training population and compare it with the matched real-only control."""
import argparse
from datetime import datetime,timezone
import sys
import numpy as np

from cotrain_formal import directory,RECIPES,SEEDS
from residual_panel import ROOT,read,sha
from pack_labels import atomic_json
sys.path.insert(0,str(ROOT/'src/native'))
import paired_native as pair


def evaluate(scale,split):
    q=ROOT/f'evidence/native/cotrain-formal-{scale}-v1'/split
    c=directory(scale)/'policies.json';spec=read(c)
    if read(q/'PASS.json')['status']!='PASS' or spec['primary']!='cotrain-synthetic_both-ensemble':
        raise ValueError('Missing formal population or coupled-training registration')
    out=ROOT/f'results/cotrain-formal-{scale}-v1'/split;out.mkdir(parents=True,exist_ok=True)
    first=out/'first-access.json'
    if not first.exists():atomic_json(first,{'opened_utc':datetime.now(timezone.utc).isoformat(),'cohort':split,
             'scale':scale,'fixed_spec_sha256':sha(c),'primary':spec['primary'],'earlier_spatial_results_known':True})
    result={}
    scope={'TUNE':'tune-confirmation','TEST':'navtest','NAVHARD':'navhard'}[split]
    for v in (['v2.2'] if split=='NAVHARD' else ['v1.1','v2.2']):
        _,tok,cases,mapping,sessions,src=pair.cohort(scope,v)
        fields=pair.score.V1_FIELDS if v=='v1.1' else pair.score.V2_FIELDS
        names=list(fields) if mapping is None else [*fields,'stage_one','stage_two']
        unit=[sessions[t] for t in tok] if mapping is None else [f'{a}/{b}' for a,b in mapping]
        sets={};sources={}
        for recipe in RECIPES:
            ps=[f'cotrain-{recipe}-s{s}' for s in SEEDS]+[f'cotrain-{recipe}-ensemble']
            traces=pair.native_rows(q/v,ps,split,v,tok)
            arrays=[pair.decode(r,tok,cases,mapping,fields) for r in traces]
            sets[recipe]=arrays[:-1];sets[recipe+'-ensemble']=arrays[-1:]
            for p,a,r in zip(ps,arrays,traces,strict=True):
                sources[p]={'score':float(a[:,names.index('score')].mean()),'sha256':r['sha256']}
        il=pair.archive_rows(scope,v,'published');sets['published-IL']=[pair.decode(r,tok,cases,mapping,fields) for r in il]
        tests={}
        for suffix in ('','-ensemble'):
            for recipe in RECIPES[1:]:
                k=recipe+suffix
                raw=pair.contrasts(sets[k],sets['extra_real'+suffix],unit,names,4000,20261202)
                tests[k]={m:{('control' if i=='IL' else 'control_each_stream' if i=='IL_each_stream' else i):d
                             for i,d in ent.items()} for m,ent in raw.items()}
        tests['both-ensemble__published-IL']=pair.contrasts(sets['synthetic_both-ensemble'],sets['published-IL'],unit,names,4000,20261202)
        mean={k:float(np.asarray(a)[:,:,names.index('score')].mean()) for k,a in sets.items()}
        rule=(45. if split=='NAVHARD' else 93. if v=='v1.1' else 90.7) if split!='TUNE' else None
        result[v]={'rows':len(tok),'blocks':len(set(unit)),'threshold_points':rule,'group_scores':mean,'per_policy':sources,
                  'paired':tests,'roster':src,'passing':[] if rule is None else [k for k,x in sources.items() if 100*x['score']>=rule]}
        print(scale,split,v,{k:round(100*d,3) for k,d in mean.items()},'passes',result[v]['passing'],flush=True)
    atomic_json(out/'summary.json',{'status':'PASS','split':split,'scale':scale,'version_results':result,'access':read(first)})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scale',required=True,choices=('20k','full'));p.add_argument('--split',required=True,choices=('TUNE','TEST','NAVHARD'))
    a=p.parse_args();evaluate(a.scale,a.split)
