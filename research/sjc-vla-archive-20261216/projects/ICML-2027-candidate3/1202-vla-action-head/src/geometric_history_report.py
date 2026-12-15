"""Select a smoothness operating point on development and estimate its paired driving outcome."""
import argparse
import sys
import numpy as np
from credit_inertia_select import no_ec
from geometric_history import BASE,FAMILIES,LAMBDAS,LOCK,REG,grid_name
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha

sys.path.insert(0,str(ROOT/'src/native'))
import paired_native as pn


def main(scope):
    area={'TUNE-dev':'tune-dev','TUNE-confirmation':'tune-confirmation','TEST':'navtest','NAVHARD':'navhard'}[scope]
    src=ROOT/'evidence/native/geometric-history-v1'/scope;pred=BASE/scope
    native=read(src/'PASS.json');pol=pred/'policies.json'
    if native['status']!='PASS' or read(pred/'PASS.json')['policy_manifest']!=sha(pol):
        raise ValueError('Missing full native evidence')
    names=[x['name'] for x in read(pol)['policies']];data={};metrics={};means={}
    for ver in native['versions']:
        ds,tok,cases,groups,sessions,roster=pn.cohort(area,ver)
        fields=pn.score.V1_FIELDS if ver=='v1.1' else pn.score.V2_FIELDS
        if groups is None:
            units=[sessions[t] for t in tok];metrics[ver]=list(fields)
        else:
            from navhard_recording_clusters import parents
            units=[v['session'] for v in parents()[4]];metrics[ver]=[*fields,'stage_one','stage_two']
        data[ver]={}
        for ref in pn.native_rows(src/ver,names,ds,ver,tok):
            name=ref['name'];array=pn.decode(ref,tok,cases,groups,fields);data[ver][name]=array
            stat=means.setdefault(name,{})
            stat[ver]=float(array[:,metrics[ver].index('score')].mean())
            if ver=='v2.2' and groups is None:
                frame=pn.load_scores(ref,tok,cases,fields,False).loc[tok]
                stat['noEC']=float(no_ec(frame).mean())
    LOCK.parent.mkdir(parents=True,exist_ok=True)
    if scope=='TUNE-dev':
        base=means['base'];choices={}
        for f in FAMILIES:
            initial='physical-ec' if f.startswith('ec-') else 'base'
            options=[{'name':initial,'lambda':0.}]+[{'name':grid_name(f,x),'lambda':x} for x in LAMBDAS if x]
            guarded=[r for r in options if all(means[r['name']][m]>=base[m]-.001-1e-10 for m in ('v1.1','noEC'))]
            if not guarded:raise ValueError('No guardrail-preserving control')
            order=lambda r:(means[r['name']]['v2.2'],-r['lambda'])
            choices[f]={'constrained':max(guarded,key=order),'metric-first':max(options,key=order)}
        best={op:max(FAMILIES[:2],key=lambda f:(means[choices[f][op]['name']]['v2.2'],-choices[f][op]['lambda'],f))
              for op in ('constrained','metric-first')}
        frozen={'status':'PASS','choices':choices,'stronger_pure_geometry':best,'native':sha(src/'PASS.json'),'registration':sha(REG)}
        if LOCK.exists() and read(LOCK)!=frozen:raise ValueError('Previously chosen geometric control changed')
        if not LOCK.exists():atomic_json(LOCK,frozen)
    frozen=read(LOCK);paired={};report={}
    for op in ('constrained','metric-first'):
        geo=frozen['choices'][frozen['stronger_pure_geometry'][op]][op]['name']
        comparisons=[('physical-ec',geo)]
        for f in FAMILIES:
            left=frozen['choices'][f][op]['name']
            comparisons.extend([(left,'physical-ec'),(left,'base')])
        for a,b in comparisons:
            for ver,arrays in data.items():
                vals=pn.contrasts([arrays[a]],[arrays[b]],units,metrics[ver],4000,20261202)
                paired.setdefault(op,{}).setdefault(ver,{})[a+'__'+b]={
                    m:{('control' if k=='IL' else 'control_each_stream' if k=='IL_each_stream' else k):v for k,v in r.items()}
                    for m,r in vals.items()}
    for ver in native['versions']:
        report[ver]={'individual_scores':{n:v[ver] for n,v in means.items()},'recordings':len(set(units)),
                     'native_group_count':len(groups) if groups else None}
    dest=ROOT/'results/geometric-history-v1'/scope;dest.mkdir(parents=True,exist_ok=True)
    atomic_json(dest/'summary.json',{'status':'PASS','scope':scope,'selection':sha(LOCK),'observations':len(tok),
                'results':report,'component_means':means,'pairs':paired,'native':sha(src/'PASS.json')})
    print(scope,{f:v['constrained'] for f,v in frozen['choices'].items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scope',required=True);main(p.parse_args().scope)
