"""Paired native results for the fixed history and synthetic-training factorial experiments."""
import argparse
from datetime import datetime,timezone
import numpy as np
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha
import sys
sys.path.insert(0,str(ROOT/'src/native'))
import paired_native as pair


def history(split):
    from credit_history_combine import SELECT,label
    from credit_action_scores import FAMILIES
    reg=read(SELECT);arms={};comparisons=[]
    for mode in ('selected','fixed'):
        for k in ('base',*FAMILIES):
            for suf in ([''] if k=='base' else ['','-ensemble']):
                key=k+suf
                names=([k] if k=='base' else [k+suf] if suf else [f'{k}-s{s}' for s in (1202,1203,1204)])
                beta=reg['choices'][key]['beta'] if mode=='selected' else .005
                arms[mode+'/'+key]=[label(n,beta) for n in names]
        for suf in ('','-ensemble'):
            left=mode+'/joint'+suf
            for c in ('base',reg['strong_comparator']['strongest'+suf],'noec'+suf,'slot'+suf,'incoming2'+suf):
                comparisons.append((left,mode+'/'+c))
    arms['original-without-inertia']=[label('base',0.)]
    for k in ('base','joint-ensemble',reg['strong_comparator']['strongest-ensemble']):
        comparisons.append(('selected/'+k,'original-without-inertia'))
    return 'credit-history-v1',SELECT,arms,comparisons


def synthetic(split,scale):
    from spatial_synthetic_train import ARMS,SEEDS
    name='spatial-synthetic-'+scale+'-v1';selection=ROOT/f'evidence/spatial-synthetic-readouts-{scale}-v1/selection.json'
    reg=read(selection);arms={'base':['psyn-base']};comp=[]
    for family in reg['deployment']:
        k=family['name']
        arms[k]=[f'psyn-{k}-s{s}' for s in SEEDS];arms[k+'-ensemble']=['psyn-'+k+'-ensemble']
    for suff in ('','-ensemble'):
        for k,h in [('joint-synthetic_both','base'),('joint-synthetic_both','noec-synthetic_both'),
                    ('joint-synthetic_both','joint-extra_real'),('noec-synthetic_both','noec-extra_real'),
                    ('joint-synthetic_native','joint-extra_real'),('joint-synthetic_imitation','joint-extra_real')]:
            comp.append((k+suff,h if h=='base' else h+suff))
    return name,selection,arms,comp


def run(a):
    name,selection,arms,compare=history(a.split) if a.study=='history' else synthetic(a.split,a.scale)
    native=ROOT/'evidence/native'/name/a.split
    status=read(native/'PASS.json')
    if status['status']!='PASS':raise ValueError('Native eval incomplete')
    out=ROOT/'results'/name/a.split;out.mkdir(parents=True,exist_ok=True)
    first=out/'first-analysis.json'
    if not first.exists():atomic_json(first,{'utc':datetime.now(timezone.utc).isoformat(),'registration':sha(selection),'native':sha(native/'PASS.json')})
    scope={'TUNE-dev':'tune-dev','TUNE-confirmation':'tune-confirmation','TEST':'navtest','NAVHARD':'navhard'}[a.split]
    result={}
    for v in status['versions']:
        split,tokens,cases,mapping,sessions,source=pair.cohort(scope,v)
        fields=pair.score.V1_FIELDS if v=='v1.1' else pair.score.V2_FIELDS
        names=list(fields) if mapping is None else [*fields,'stage_one','stage_two']
        unit=[sessions[t] for t in tokens] if mapping is None else [f'{i}/{j}' for i,j in mapping]
        ps=sorted({k for vv in arms.values() for k in vv})
        ref=pair.native_rows(native/v,ps,split,v,tokens)
        scores={r['name']:pair.decode(r,tokens,cases,mapping,fields) for r in ref}
        groups={k:[scores[x] for x in family] for k,family in arms.items()}
        stats={k:float(np.asarray(val)[:,:,names.index('score')].mean()) for k,val in groups.items()}
        pairs={}
        for left,right in dict.fromkeys(compare):
            row=pair.contrasts(groups[left],groups[right],unit,names,4000,20261202)
            pairs[left+'__'+right]={m:{('control' if k=='IL' else 'control_each_stream' if k=='IL_each_stream' else k):x for k,x in d.items()}
                                    for m,d in row.items()}
        result[v]={'group_means':stats,'paired':pairs,'individual_scores':{k:float(s[:,names.index('score')].mean()) for k,s in scores.items()},
                   'observations':len(tokens),'clusters':len(set(unit)),'roster':source}
        main='selected/joint-ensemble' if a.study=='history' else 'joint-synthetic_both-ensemble'
        print(name,a.split,v,main,round(100*stats[main],4),flush=True)
    atomic_json(out/'summary.json',{'status':'PASS','study':name,'split':a.split,'selection':sha(selection),
                                   'source':sha(native/'PASS.json'),'results':result})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--study',required=True,choices=('history','synthetic'));p.add_argument('--scale',choices=('small','full'))
    p.add_argument('--split',required=True,choices=('TUNE-dev','TUNE-confirmation','TEST','NAVHARD'));run(p.parse_args())
